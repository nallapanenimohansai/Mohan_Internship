# Week 02 – Study-Time Statistics and Gradient Descent

This practical explores descriptive statistics, relationships between paired observations and learning-rate selection using Python, NumPy and Matplotlib.

## Data
The independent experiment uses eight synthetic study-hour and quiz-mark pairs from the original project. The walkthrough retains the study material's original inputs. No personal student records are used.

## Run
```sh
python -m pip install -r requirements.txt
python study_statistics.py
python walkthrough/lesson.py
python walkthrough/statistics_workshop.py
python walkthrough/learn_one_weight.py
```
The independent script saves the graph automatically without opening a window. Recorded console results are included in output.txt and the walkthrough folder.

## Results and observations
Population variance divides by N (ddof=0); sample variance divides by N-1 (ddof=1). The independent covariance uses the sample convention.

| Learning rate | Final MSE (100 iterations) |
|---|---:|
| 0.01 | 59.4240 |
| 0.05 | 7.2355 |
| 0.1 | 966390708.9497 |
| Least-squares (exact) | 2.2475 |

All runs start with zero weight and bias. Rate 0.01 converges slowly, 0.05 gets much closer to the exact least-squares line (w = 11.96, b = 31.11), and 0.1 diverges for these unscaled inputs. The graph shows the least-squares MSE as a dashed reference line. Replacing the last study-hour value with 25 increases the mean from 2.8125 to 5.3125 but leaves the median at 2.75. This deliberately invalid daily value tests outlier sensitivity. Constant vectors have zero variance; correlation is reported as undefined rather than dividing by zero.

The strong positive correlation does not establish causation. The small synthetic dataset limits generalization.

## Modifications in this version
- Added a third learning rate (0.05) to show a rate between slow convergence and divergence.
- Compared gradient descent with the exact least-squares fit from `np.polyfit`, and print the learned w and b for each rate.
- Added the range to the descriptive statistics.
- Rounded console output to 4 decimal places and moved the settings into constants (`LEARNING_RATES`, `ITERATIONS`).

## Files
- study_statistics.py: independent experiment
- calculations.md: mathematical working
- output.txt: recorded independent results
- loss_comparison.png: logarithmic loss comparison
- walkthrough/: three guided programs and their outputs
