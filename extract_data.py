
def get_teams(file):
    """
    Extract the picked heros for each team
    """
    pick_ban = file['picks_bans']
    
    #Extract the picked heros for each team
    radiant = [row['hero_id'] for row in pick_ban
        if row['is_pick'] and row['team'] ==0]
    dire = [row['hero_id'] for row in pick_ban
        if row['is_pick'] and row['team'] ==1]
    
    #Extract the banned heros for each team
    radiant_banned = [row['hero_id'] for row in pick_ban
        if not row['is_pick'] and row['team'] ==0]
    dire_banned = [row['hero_id'] for row in pick_ban
        if not row['is_pick'] and row['team'] ==1]
    
    heros = dict()
    heros['radiant_heros'] = [radiant]
    heros['dire_heros'] = [dire]
    heros['radiant_banned_heros'] = [radiant_banned]
    heros['dire_banned_heros'] = [dire_banned]
    return heros

default_keys = ['match_id','radiant_win','duration',
                    'start_time','region','picks_bans',#'players',
                    'radiant_gold_adv','radiant_xp_adv',
                    'dire_score','radiant_score','comeback','stomp']

def match_data(match,keys=default_keys):
    '''
    Extract the desired data from the json
    '''
    match_data = {key: match[key] for key in keys }
    if 'picks_bans' in keys:
        
        heros = get_teams(match)
        match.pop('picks_bans')
        match.update(heros)
        
    if 'radiant_gold_adv' in keys:
        
        gold_adv = match['radiant_gold_adv'][-1]
        match['radiant_gold_adv'] =  gold_adv
        
    if 'radiant_xp_adv' in keys:
        
        xp_adv = match['radiant_xp_adv'][-1]
        match['radiant_xp_adv'] =  xp_adv
        
    if 'start_time' in keys:
        
        from datetime import datetime
        timestamp = match['start_time']
        match['start_time'] = datetime.fromtimestamp(timestamp)
        
    return match




