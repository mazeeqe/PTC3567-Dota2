import requests
import json
import pandas as pd
import time

def GetMatch(match_id):
    '''
    This function will get the match data from the string
    and return a json file
    '''
    url = "https://api.opendota.com/api/matches/" 
    data = requests.get(url + match_id)
    
    return data.json()
    
def SaveMatch(match,OutputPath):
    '''
    Will save the json file into the diretory
    It is expetect to the diretory have the bar included
    
    Correct: MyFolder/
    Incorrect: MyFolder
    '''
    match_id = match["match_id"]
    
    with open(f"{OutputPath}Match_{match_id}.json", "w") as outfile:
        json.dump(match, outfile)
        print(f"Match {match_id} Saved")
        
    return

def ParsedMatches(ParsedPath):
    '''
    Will get random samples of parsed matches,
    parsed matches has all data fields filled.
    
    ParsedPath -> Output FOLDER Path
    '''
    #Start by requesting the data
    url = "https://api.opendota.com/api/parsedMatches"
    data = requests.get(url)
    parsed_matches = data.json()
    
    #Let's organize the data based on time of request   

    now = int(time.time())
    
    with open(f"{ParsedPath}ParsedList_{now}.json","w") as outfile:
        json.dump(parsed_matches,outfile)
        print("Parsed List Saved")
    
    return now

def GetParsedList(InputPath,OutputPath):
    '''
    Gets the match data from a list of match id from json file
    
    InputPath -> Input FILE Path
    OutputPath -> Output FOLDER Path
    '''
    
    #Start by loading the json
    with open(InputPath) as file:
        json_file = json.load(file)
        print("Json Read")
    
    #The json needs to be turned into a list
    match_list = list(json_file)
    #Every item in the list is dictionary, we only need the match id
    matches = [match_id['match_id'] for match_id in match_list]
    
    count = 1
    for match_id in matches:
        match = GetMatch(str(match_id))
        SaveMatch(match,OutputPath)
        
        time.sleep(1.2) #API has a limit of 60 calls per minute
        print(count,"%")
        count += 1
        
    print("All Matches Saved")
    
    return

def GetCycle(ParsedPath,OutputPath):
    '''
    Runs a single cycle of data colecting,
    Parsed Matches json -> 100 Individual matches json
    
    ParsedPath -> Input FOLDER Path
    OutputPath -> Output FOLDER Path
    '''
    #We will measure the time taken
    start = time.time()
    #Start by geting 100 match id samples
    time_collected = ParsedMatches(ParsedPath)
    
    InputPath = f"{ParsedPath}ParsedList_{time_collected}.json"
    GetParsedList(InputPath,OutputPath)
    
    end = time.time()
    print(f"Cycle Sucessfull - Time Taken: {end-start} s")
    
    return