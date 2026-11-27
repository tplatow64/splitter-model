# All code in this file was written by me unless otherwise specified.

import matplotlib.pyplot as plt
import numpy as np
import csv
import mplcursors

# This function takes in a row from the data csv file formatted as a dict and calculates
# a score for the row, based on the player's average splitter metrics
def calculate_score(row: dict):
    # Cast all numeric values to float so we can work with them directly later
    # If they aren't numeric (i.e. player name), do nothing
    for key, value in row.items():
        try:
            row[key] = float(value)
        except:
            pass
    # Start with a base score of 100
    score = 100
    # Multiply by 1 - expected batting average allowed (hitters make bad contact against it that usually results in an out)
    score = score * (1-row['xba'])
    # Add the strikeout rate - walk rate (strikeouts are good, walks are bad)
    score = score + (row['k_percent'] - row['bb_percent'])
    # Subtract average launch angle (keeping the launch angle low creates more ground balls, which limit the damage on a base hit)
    score = score - row['launch_angle']
    # Add downward movement above average (the idea of a splitter is that it drops down suddenly, so the batter swings over it)
    # The *12 is because the data file lists it in feet but the website lists it in inches, so convert
    score = score + (row['api_break_z_with_gravity']*12 - 33.7)
    # If pitch velocity is higher than average, give a small bonus (gas is good, but the idea of a splitter is that it's an offspeed pitch)
    velo_above_avg = row['velocity'] - 86.5
    if(velo_above_avg > 0):
        score = score + velo_above_avg

    # Return the final score
    return score


# This function takes a dictionary of player_name: score key/value pairs and both prints it to the terminal and outputs it to a file
def print_leaders(leaderboard: dict):
    with open('leaders_2025.csv','w', encoding='utf-8-sig') as output_file:
        output_file.write('"player_name","score"\n')
        for key in leaderboard:
            value = leaderboard[key]
            print(f'{key}: {value}',end='\n')
            output_file.write(f'"{key}", {value}\n')

# Convert player names from 'lastname, firstname' format to 'firstname lastname' format for better readability on plot hover
def format_name(name: str):
    split_name = name.split(', ')
    return f'{split_name[1]} {split_name[0]}'

with open('splitters_2025_aug_12.csv', encoding='utf-8-sig') as file:
    reader = csv.DictReader(file)
    # we need to keep track of the model scores, pitch percentages and names of each player we run through the model, so declare lists for that
    scores = []
    pitches = []
    names = []
    # create a dictionary to hold player_name: model score key/value pairs
    leaderboard = dict()
    for row in reader:
        # each row in the file corresponds to a player
        # for each player, calculate the score and log the relevant stats in the lists we created earlier
        score = calculate_score(row)
        scores.append(score)
        pitches.append(row['pitch_percent'])
        names.append(format_name(row['player_name']))
        # add the player name and model score to the dictionary from earlier
        leaderboard.update({row['player_name']: score})
    # turn our lists of pitch percent and model scores into numpy arrays so we can use numpy to do a fit line later
    pitches = np.array(pitches)
    scores = np.array(scores)
    # This line came from someone on StackOverflow, sorts the leaderboard dictionary by score
    leaderboard = dict(sorted(leaderboard.items(), key=lambda item: item[1], reverse=True))
    # print out all the scores in order from best to worst and log to an output file leaders.csv
    print_leaders(leaderboard)
    # create a plot of pitch percentage vs model score
    plot = plt.scatter(pitches, scores, c=scores, cmap='coolwarm')
    # These 4 lines came from ChatGPT, prompt "how to show labels when hovering over points in a matplotlib scatter plot?"
    # Modified slightly to work in this specific scenario, though it doesn't seem to actually work in the jupyter notebook output
    cursor = mplcursors.cursor(plot, hover=True)
    @cursor.connect('add')
    def on_add(sel):
        sel.annotation.set_text(f'{names[sel.index]}')

    # these two lines came from statology and plot the fit line
    a, b = np.polyfit(pitches, scores, 1)
    plt.plot(pitches, a*pitches+b, color='red')
    # add labels
    plt.title('Splitter Usage vs. Model Score')
    plt.xlabel('Splitter Usage (%)')
    plt.ylabel('Model Score')
    plt.show()