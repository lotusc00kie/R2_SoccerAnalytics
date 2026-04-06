import pandas as pd
import json
from pathlib import Path
import csv
import os

TEAM_NAME = "Pafos"
PASS_EVENT_ID = 30

try:
    match_ids = []

    # Read matches.csv
    with open(matches_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if TEAM_NAME.lower() in row["home"].lower() or TEAM_NAME.lower() in row["away"].lower():
                match_ids.append(row["statsbomb"])

    pass_count = 0

    # Loop over each match file
    for match_id in match_ids:
        file_path = os.path.join(events_folder, f"{match_id}.json")
        if os.path.exists(file_path):
            with open(file_path, encoding="utf-8") as f:
                events = json.load(f)

            # Count passes by Pafos
            for event in events:
                if event["type"]["id"] == PASS_EVENT_ID:
                    if "team" in event and event["team"]["name"] == TEAM_NAME:
                        pass_count += 1
        else:
            print(f"Warning: File {match_id}.json not found.")

    print(f"Total number of passes by Pafos across all league-phase matches: {pass_count}")

except FileNotFoundError:
    print(f"Error: The file at {matches_file} was not found.")
except Exception as e:
    print(f"An error occurred: {e}") 
