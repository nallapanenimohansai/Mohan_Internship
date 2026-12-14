import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

hours = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 5])
marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])
LEARNING_RATES = (0.01, 0.05, 0.1)
ITERATIONS = 100


def describe(x):
    for name, value in [('Mean', x.mean()),
                        ('Median', np.median(x)),
                        ('Population variance', x.var()),
                        ('Sample variance', x.var(ddof=1)),
                        ('Population standard deviation', x.std()),
                        ('Sample standard deviation', x.std(ddof=1)),
                        ('Range', x.max() - x.min())]:
        print(f'{name}: {value:.4f}')


def correlation(x, y):
    return 'Undefined: constant vector' if x.std() == 0 or y.std() == 0 else np.corrcoef(x, y)[0, 1]


def gradient_descent(x, y, rate, iterations=ITERATIONS):
    w = b = 0.0
    losses = []
    for _ in range(iterations):
        error = w * x + b - y
        w -= rate * 2 * np.mean(error * x)
        b -= rate * 2 * np.mean(error)
        losses.append(np.mean((w * x + b - y) ** 2))
    return losses, w, b


if __name__ == '__main__':
    print('Original study hours'); describe(hours)
    print('Dot product:', np.dot([2, 3, 4], [5, 6, 7]))
    print(f'Sample covariance: {np.cov(hours, marks)[0, 1]:.4f}')
    print(f'Correlation: {correlation(hours, marks):.4f}')

    outlier = hours.copy(); outlier[-1] = 25
    print('\nOutlier test'); describe(outlier)

    constant = np.full(8, 5.0)
    print('\nConstant vector test'); describe(constant)
    print('Correlation:', correlation(constant, marks))

    # Exact least-squares line, used as the target for gradient descent
    best_w, best_b = np.polyfit(hours, marks, 1)
    best_loss = np.mean((best_w * hours + best_b - marks) ** 2)
    print(f'\nLeast-squares fit: w = {best_w:.4f}, b = {best_b:.4f}, MSE = {best_loss:.4f}')

    print('\nGradient descent')
    for rate in LEARNING_RATES:
        losses, w, b = gradient_descent(hours, marks, rate)
        print(f'Learning rate {rate}: final loss = {losses[-1]:.4f}, w = {w:.4f}, b = {b:.4f}')
        plt.plot(range(1, ITERATIONS + 1), losses, label=f'Rate = {rate}')

    plt.axhline(best_loss, color='black', linestyle='--', linewidth=1, label='Least-squares MSE')
    plt.xlabel('Iteration'); plt.ylabel('Mean squared error'); plt.title('Learning rate comparison')
    plt.yscale('log'); plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(Path(__file__).with_name('loss_comparison.png')); plt.close()
