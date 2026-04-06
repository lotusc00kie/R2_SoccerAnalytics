import json
import os
import matplotlib.pyplot as plt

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

players = list(all_sort.keys())[:10]
success_val = [success[player] for player in players]
fail_val = [fail[player] for player in players]  

fig, ax = plt.subplots(figsize=(14, 8))
ax.bar(players, success_val, color='#32D962', label='Successful')
ax.bar(players, fail_val, bottom=success_val, color='#C90E0E', label='Failed')

for i, (s, f) in enumerate(zip(success_val, fail_val)):
    ax.text(i, s + f + 0.5, f"{s}/{s+f}", ha='center', va='bottom', fontweight='bold')

ax.set_title("Pafos - Top 10 Ball Recoveries per Player (Champions League)", fontsize=16)
ax.legend()
plt.xticks(rotation=45, ha='right')  
ax.set_ylim(0, max([s+f for s,f in zip(success_val, fail_val)]) * 1.15)
plt.tight_layout()
plt.subplots_adjust(bottom=0.32)
plt.savefig("Pafos_ball_recoveries.png", dpi=300, bbox_inches='tight')
plt.show()

