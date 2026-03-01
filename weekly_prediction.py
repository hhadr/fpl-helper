import requests
import pandas as pd
import xgboost as xgb
import numpy as np
import time
import os
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --- 1. ROBUST DATA FETCHER ---

def get_robust_session():
    """Creates a requests session that automatically retries failed connections."""
    session = requests.Session()
    # Retry up to 3 times, with a backoff delay, on typical server errors
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    return session

def fetch_fpl_data(csv_filename="master_fpl_history.csv"):
    session = get_robust_session()
    
    print("1. Fetching base player list from FPL API...")
    bootstrap_url = 'https://fantasy.premierleague.com/api/bootstrap-static/'
    r = session.get(bootstrap_url, timeout=10)
    json_data = r.json()
    
    players_df = pd.DataFrame(json_data['elements'])
    players_dict = pd.Series(players_df.web_name.values, index=players_df.id).to_dict()
    active_players = players_df[players_df['total_points'] > 0]['id'].tolist()
    # Get Player Positions (1=GK, 2=DEF, 3=MID, 4=FWD) and Team ID
    players_pos = pd.Series(players_df.element_type.values, index=players_df.id).to_dict()
    players_team = pd.Series(players_df.team.values, index=players_df.id).to_dict()

    teams_df = pd.DataFrame(json_data['teams'])

    team_att_home = pd.Series(teams_df.strength_attack_home.values, index=teams_df.id).to_dict()
    team_att_away = pd.Series(teams_df.strength_attack_away.values, index=teams_df.id).to_dict()
    team_def_home = pd.Series(teams_df.strength_defence_home.values, index=teams_df.id).to_dict()
    team_def_away = pd.Series(teams_df.strength_defence_away.values, index=teams_df.id).to_dict()
    
    # Check for existing local database
    if os.path.exists(csv_filename):
        print(f"2. Found local database '{csv_filename}'. Loading...")
        master_df = pd.read_csv(csv_filename)
    else:
        print("2. No local database found. Starting fresh (this will take ~1-2 minutes)...")
        master_df = pd.DataFrame()
        
    print(f"3. Updating history & fetching fixtures for {len(active_players)} players...")
    
    new_data_rows = []
    all_fixtures = []
    
    for count, player_id in enumerate(active_players):
        # Progress indicator and auto-save
        if count % 50 == 0 and count > 0:
            print(f"   ...processed {count}/{len(active_players)} players...")
            if new_data_rows:
                temp_df = pd.DataFrame(new_data_rows)
                if not master_df.empty:
                    master_df = pd.concat([master_df, temp_df], ignore_index=True).drop_duplicates(subset=['player_id', 'round'])
                else:
                    master_df = temp_df
                master_df.to_csv(csv_filename, index=False)
                new_data_rows = [] # Clear buffer after saving
            time.sleep(1) # Polite pause
            
        player_url = f'https://fantasy.premierleague.com/api/element-summary/{player_id}/'
        
        try:
            player_data = session.get(player_url, timeout=10).json()
            
            # A. Process History (for caching)
            for h in player_data['history']:
                h['player_id'] = player_id
                # Only append if we don't already have this exact gameweek for this player
                if not master_df.empty:
                    exists = ((master_df['player_id'] == player_id) & (master_df['round'] == h['round'])).any()
                    if exists:
                        continue 
                new_data_rows.append(h)
                
            # B. Process Upcoming Fixtures (kept in memory, not saved to history CSV)
            fixtures = player_data['fixtures']
            if fixtures:
                next_fix = fixtures[0]
                opp_team = next_fix['team_a'] if next_fix['is_home'] else next_fix['team_h']
                all_fixtures.append({
                    'player_id': player_id,
                    'next_gw': next_fix['event'],
                    'is_home': 1 if next_fix['is_home'] else 0,
                    'opponent_team': opp_team
                })
                
        except Exception as e:
            print(f"   [!] Timeout/Error for player ID {player_id}: {e}. Skipping...")
            continue 

    # Final save of any remaining new data
    if new_data_rows:
        temp_df = pd.DataFrame(new_data_rows)
        if not master_df.empty:
            master_df = pd.concat([master_df, temp_df], ignore_index=True).drop_duplicates(subset=['player_id', 'round'])
        else:
            master_df = temp_df
    
    master_df.to_csv(csv_filename, index=False)
    print(f"✅ Data update complete! Master database has {len(master_df)} rows.")
    
    fixtures_df = pd.DataFrame(all_fixtures)
    return master_df, fixtures_df, players_dict, players_pos, players_team, team_att_home, team_att_away, team_def_home, team_def_away

# --- 2. FEATURE ENGINEERING ---

def engineer_features(history_df, fixtures_df, players_pos, players_team, att_home, att_away, def_home, def_away):
    print("4. Engineering lagged features (rolling averages)...")
    
    df = history_df.sort_values(['player_id', 'round']).copy()

    df['position'] = df['player_id'].map(players_pos)
    df['team_id'] = df['player_id'].map(players_team)
    
    cols_to_float = ['expected_goals', 'expected_assists', 'expected_goal_involvements', 'expected_goals_conceded', 'threat', 'creativity']
    for col in cols_to_float:
        if col in df.columns:
            df[col] = df[col].astype(float)
            
    # Lagged Features (What did they do LAST week?)
    df['last_points'] = df.groupby('player_id')['total_points'].shift(1)
    df['last_minutes'] = df.groupby('player_id')['minutes'].shift(1)
    df['last_xgi'] = df.groupby('player_id')['expected_goal_involvements'].shift(1)
    df['last_xgc'] = df.groupby('player_id')['expected_goals_conceded'].shift(1)
    df['last_bps'] = df.groupby('player_id')['bps'].shift(1)
    df['last_threat'] = df.groupby('player_id')['threat'].shift(1)

    df['is_home'] = df['was_home'].astype(int)
    # Drop rows without historical lag (e.g., GW1)
    df = df.dropna(subset=['last_points', 'last_minutes'])
    
    # --- ADVANCED TEAM STRENGTH MATCHUP ---
    # For historical data:
    df['team_attack_strength'] = df.apply(lambda r: att_home.get(r['player_team'], 1000) if r['is_home'] else att_away.get(r['player_team'], 1000), axis=1)
    df['opp_defense_strength'] = df.apply(lambda r: def_away.get(r['opponent_team'], 1000) if r['is_home'] else def_home.get(r['opponent_team'], 1000), axis=1)
    
    df['team_defense_strength'] = df.apply(lambda r: def_home.get(r['player_team'], 1000) if r['is_home'] else def_away.get(r['player_team'], 1000), axis=1)
    df['opp_attack_strength'] = df.apply(lambda r: att_away.get(r['opponent_team'], 1000) if r['is_home'] else att_home.get(r['opponent_team'], 1000), axis=1)


    # PREPARE FUTURE DATA (The upcoming Gameweek)
    latest_stats_idx = history_df.groupby('player_id')['round'].idxmax()
    latest_stats = history_df.loc[latest_stats_idx].copy()
    
    future_df = latest_stats.merge(fixtures_df, on='player_id', how='inner')
    
    future_df['position'] = future_df['player_id'].map(players_pos)
    future_df['player_team'] = future_df['player_id'].map(players_team)


    future_df['last_points'] = future_df['total_points']
    future_df['last_minutes'] = future_df['minutes']
    future_df['last_xgi'] = future_df['expected_goal_involvements'].astype(float)
    future_df['last_xgc'] = future_df['expected_goals_conceded'].astype(float)
    future_df['last_bps'] = future_df['bps'].astype(float)
    future_df['last_threat'] = future_df['threat'].astype(float)
    future_df['value'] = future_df['value']

    # Future Matchups
    future_df['team_attack_strength'] = future_df.apply(lambda r: att_home.get(r['player_team'], 1000) if r['is_home'] else att_away.get(r['player_team'], 1000), axis=1)
    future_df['opp_defense_strength'] = future_df.apply(lambda r: def_away.get(r['opponent_team'], 1000) if r['is_home'] else def_home.get(r['opponent_team'], 1000), axis=1)
    future_df['team_defense_strength'] = future_df.apply(lambda r: def_home.get(r['player_team'], 1000) if r['is_home'] else def_away.get(r['player_team'], 1000), axis=1)
    future_df['opp_attack_strength'] = future_df.apply(lambda r: att_away.get(r['opponent_team'], 1000) if r['is_home'] else att_home.get(r['opponent_team'], 1000), axis=1)

    return df, future_df

# --- 3. ML TRAINING & PREDICTION ---

def train_and_predict(train_df, future_df, players_dict):
    print("5. Training XGBoost Model on historical data...")
    
    features = [
        'position', 
        'last_minutes', 
        'last_xgi', 
        'last_xgc', 
        'last_threat', 
        'last_bps',
        'value', 
        'is_home', 
        'team_attack_strength', 
        'opp_defense_strength',
        'team_defense_strength',
        'opp_attack_strength'
    ]
    target = 'total_points'
    
    X_train = train_df[features]
    y_train = train_df[target]
    X_predict = future_df[features]
    
    model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    print("6. Predicting upcoming Gameweek points...")
    future_df['predicted_points'] = model.predict(X_predict)
    future_df['player_name'] = future_df['player_id'].map(players_dict)
    
    # Filter out bench fodder (only show players who played a decent amount recently)
    likely_starters = future_df[future_df['last_minutes'] > 45].copy()
    likely_starters['value'] = likely_starters['value'] / 10 # Convert price to standard FPL format (e.g., 125 -> 12.5)
    
    top_picks = likely_starters[['player_name', 'next_gw', 'value', 'predicted_points']].sort_values(by='predicted_points', ascending=False)
    
    print("\n" + "="*50)
    print("🏆 TOP 15 PREDICTED PLAYERS FOR UPCOMING GAMEWEEK 🏆")
    print("="*50)
    print(top_picks.head(15).to_string(index=False))

# --- EXECUTE SCRIPT ---
if __name__ == "__main__":
    try:
        hist_df, fix_df, p_dict, str_home, str_away = fetch_fpl_data()
        train_data, future_data = engineer_features(hist_df, fix_df, str_home, str_away)
        train_and_predict(train_data, future_data, p_dict)
    except KeyboardInterrupt:
        print("\n[!] Script terminated by user.")
    except Exception as e:
        print(f"\n[!] A fatal error occurred: {e}")