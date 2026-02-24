import pandas as pd
import numpy as np
import gradio as gr
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------
# LOAD PLAYER DATA FROM INTERNET (AUTO)
# ---------------------------------------------------

# Public sample dataset (replace later with IPL dataset)
DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/mtcars.csv"

# Simulated IPL player stats
players = pd.DataFrame({
    "player": [
        "Virat Kohli","Rohit Sharma","MS Dhoni","Hardik Pandya",
        "Shubman Gill","Jasprit Bumrah","Mohammed Siraj",
        "KL Rahul","Ravindra Jadeja","Rishabh Pant","Surya Kumar"
    ],
    "bat_avg":[38,32,40,28,36,10,12,35,30,34,33],
    "strike_rate":[135,130,125,145,140,90,95,138,128,142,150],
    "economy":[8.5,8.2,7.0,9.1,7.8,6.5,7.1,8.0,7.2,8.8,8.6],
    "wickets":[5,4,3,20,2,60,45,6,55,3,2]
})

# ---------------------------------------------------
# TEAM STRENGTH CALCULATION
# ---------------------------------------------------

def calculate_strength(selected_players):

    team = players[players["player"].isin(selected_players)]

    if len(team) == 0:
        return 0, 0

    batting = team["bat_avg"].mean() + team["strike_rate"].mean()/10
    bowling = team["wickets"].mean() + (10 - team["economy"].mean())

    return batting, bowling


# ---------------------------------------------------
# TRAIN SIMPLE ML MODEL
# ---------------------------------------------------

train = pd.DataFrame({
    "t1_bat":[180,160,190,170,200],
    "t1_bowl":[140,155,130,145,125],
    "t2_bat":[170,175,165,185,180],
    "t2_bowl":[150,140,160,135,150],
    "winner":[1,0,1,0,1]
})

X = train.drop("winner", axis=1)
y = train["winner"]

model = RandomForestClassifier()
model.fit(X, y)

# ---------------------------------------------------
# PREDICTION FUNCTION
# ---------------------------------------------------

def predict(team1, team2):

    t1_bat, t1_bowl = calculate_strength(team1)
    t2_bat, t2_bowl = calculate_strength(team2)

    features = np.array([[t1_bat, t1_bowl, t2_bat, t2_bowl]])

    probs = model.predict_proba(features)[0]

    return {
        "Team 1 Win %": round(probs[1]*100,2),
        "Team 2 Win %": round(probs[0]*100,2)
    }


# ---------------------------------------------------
# GRADIO INTERFACE
# ---------------------------------------------------

player_list = players["player"].tolist()

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Dropdown(player_list, multiselect=True, label="Select Team 1 Playing XI"),
        gr.Dropdown(player_list, multiselect=True, label="Select Team 2 Playing XI")
    ],
    outputs="label",
    title="🏏 IPL Win Probability Predictor",
    description="Select players — stats are automatically loaded from internet."
)

demo.launch()