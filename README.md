## 1. Project Overview

This CPE 595 project uses reinforcement learning to play the original PegglePy Level 1 board. It includes three pretrained Deep Q-Network (DQN) models for clearing orange pegs or clearing the full board.

## 2. Installation

The project was tested with **Python 3.12.1** on Windows. From the project root, create and activate a virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

Install the dependencies in the activated environment.

```text
python -m pip install numpy==1.26.4 pandas==3.0.6 matplotlib==3.11.2 torch==2.15.0 gymnasium==1.4.0 stable-baselines3==2.9.2 "notebook>=7,<8" ipykernel==7.4.0 pytest==9.2.0
```

## 3. Running the Program

Start the program from the project root.

```text
python play.py
```

1. **Model 1 — Standard DQN** clears the orange pegs.
2. **Model 2 — Standard DQN** clears all 77 pegs.
3. **Model 3 — Demonstration-assisted DQN** clears all 77 pegs.

Choose an existing pretrained checkpoint for immediate playback or train a new model from scratch. Choose **visual** mode to watch the game or **headless** mode to run in the terminal. Visual mode uses Matplotlib with a Python installation that supports Tk. Use headless mode for training and visual mode for demonstrating the pretrained models. Newly trained models may produce different results from the saved checkpoints.

Model 1 lets you choose a random orange arrangement, the previously verified winning arrangement (seed `50119`), or a custom seed. Use the printed seed to replay an arrangement.

## 4. Running the Jupyter Notebook

Launch Jupyter Notebook from the project root with the same environment active.

```text
jupyter notebook
```

Open `main.ipynb`, select the **Python 3** kernel from the project environment, and choose **Run All**. The notebook reads the saved evaluations and replays the three existing DQN checkpoints to generate the report tables, graphs, and gameplay screenshots. It saves the figures in `results/regenerated_figures/` and runs without training.

## 5. Basic Visual Controls

- **Space** pauses or resumes animation.
- Press `+` or `=` to speed up animation.
- Press `-` to slow down animation.
