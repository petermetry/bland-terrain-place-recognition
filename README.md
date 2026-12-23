# Recognising a place from its rocks

A rover that drives back along its own track sees the same ground from the other side, and image-based loop closure fails. This project compares three ways of recognising a place on simulated drives over bland, volcanic-looking terrain. The idea that works is to match the pattern of rocks in small local elevation maps.

![Driving the track and closing the loop](figures/drive.gif)

![Example](figures/example.png)

## Results

Eight test drives of 232 m, with a small loop driven twice and the way back on the outbound track:

| recogniser | same direction | opposite direction | wrong matches | median track error |
|---|---:|---:|---:|---:|
| odometry only | | | | 4.2 m |
| bag of words (ORB, PnP check) | **99.6 %** | 0 % | 1 | 2.5 m |
| polar elevation map | 0.6 % | 0 % | 0 | |
| **rock constellation** | 76 % | **38 %** | 3 | **1.5 m** |

![Results](figures/results.png)

The same place, matched by image features and by rocks. In the opposite direction not one of the 14 similar features is right, while 23 rocks agree:

![Matches](figures/matches.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt      # a C compiler is needed for the renderer
cd src
python run.py       # renders 13 drives, runs all recognisers and the pose graph; about an hour on two cores
python figures.py   # needs results/example.pkl, which run.py writes
python explain.py   # matches.png
python animate.py   # drive.gif; needs ffmpeg and results/cache, which run.py writes
```

| file | purpose |
|---|---|
| `src/dataset.py` | terrain, track, odometry with drift, stereo images |
| `src/recognisers.py` | bag of words, polar elevation map, rock constellation |
| `src/run.py` | thresholds from validation drives, recall and precision, SE(2) pose graph |

## Limits

Images are rendered. The method needs rocks: here 2 % of the ground is covered. The search is a plain loop over old maps and takes about a second per image.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
