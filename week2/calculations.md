# Mathematical working

Study hours: 1, 1.5, 2, 2.5, 3, 3.5, 4, 5.
Quiz marks: 42, 48, 55, 62, 68, 74, 81, 88.

- Mean = 22.5 / 8 = 2.8125.
- Median = (2.5 + 3) / 2 = 2.75.
- Sum of squared deviations from the mean = 12.46875.
- Population variance = 12.46875 / 8 = 1.55859375.
- Sample variance = 12.46875 / 7 = 1.78125.
- Population SD = sqrt(1.55859375) = 1.2484.
- Sample SD = sqrt(1.78125) = 1.3346.
- Dot product = 2(5) + 3(6) + 4(7) = 56.
- Sample covariance = sum of paired deviations / 7 = 21.3035714.
- Pearson correlation = sample covariance / product of sample standard deviations = 0.9949972. Association is not causation.

## Gradient descent
Prediction = w*x + b. MSE = mean((prediction - y)^2).
Update w and b by subtracting the learning rate multiplied by their respective MSE gradients. After 100 updates, the losses are 59.4240 (0.01), 7.2355 (0.05) and 966390708.9497 (0.1).

The exact least-squares line is w = 11.9599, b = 31.1128 with MSE 2.2475, the lowest loss any rate can reach.

Range of study hours = 5 - 1 = 4.

## Boundary tests
Outlier mean = 42.5 / 8 = 5.3125; median = 2.75. Population variance rises to 56.24609375. The 25-hour value is intentionally invalid. A constant vector of eight fives has zero variance and undefined Pearson correlation.
