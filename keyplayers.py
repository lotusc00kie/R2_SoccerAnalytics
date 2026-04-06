import json
import os

folder = r"C:\Users\jhaya\Desktop\ETH\FS26\Soccer Analytics\statsbomb"

all = {}
success = {}
fail = {}

for file in  os.listdir(folder):
    if file.endswith(".json"):
        with open(os.path.join(folder, file), encoding="utf-8") as f:
            data = json.load(f)
            for event in data:
                if "possession_team" in event and event["possession_team"]["name"] == "Pafos":
                    if event["type"]["name"] == "Ball Recovery":
                        player = event["player"]["name"]
                        if player not in all:
                            all[player] = 0
                            success[player] = 0
                            fail[player] = 0
                        
                        all[player] += 1

                        if "ball_recovery" in event and event["ball_recovery"].get("recovery_failure") == True:
                            fail[player] += 1
                        else:
                            success[player] += 1
                        
all_sort = dict(sorted(all.items(), key=lambda item: item[1], reverse=True))
success_sort = dict(sorted(success.items(), key=lambda item: item[1], reverse=True))
fail_sort = dict(sorted(fail.items(), key=lambda item: item[1], reverse=True))

print("ALL:")
for key in all_sort:
    print(f"{key}: {all[key]}")
print("SUCCESSFUL:")
for key in success_sort:
    print(f"{key}: {success[key]}")
print("FAILED:")
for key in fail_sort:
    print(f"{key}: {fail[key]}")    