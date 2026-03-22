import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings('ignore')

#Plot config
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 100
plt.ion()

#Load & Preprocess Data
def load_data(file_path="Data4Regression.xlsx"):
    """Load train/test data, standardize, augment, generate smooth x for plots"""

    train = pd.read_excel(file_path, sheet_name=0)
    test = pd.read_excel(file_path, sheet_name=1)
    
    X_train = train.iloc[:, 0].values.reshape(-1, 1)
    y_train = train.iloc[:, 1].values
    X_test = test.iloc[:, 0].values.reshape(-1, 1)
    y_test = test.iloc[:, 1].values
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    def augment(X): return np.hstack([np.ones((X.shape[0], 1)), X])
    X_train_aug = augment(X_train_scaled)
    X_test_aug = augment(X_test_scaled)
    
    x_smooth = np.linspace(min(X_train.min(), X_test.min()), 
                           max(X_train.max(), X_test.max()), 200).reshape(-1, 1)
    x_smooth_scaled = scaler.transform(x_smooth)
    x_smooth_aug = augment(x_smooth_scaled)
    
    print("    Data Info    ")
    print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    return (X_train, X_train_scaled, X_train_aug, y_train,
            X_test, X_test_scaled, X_test_aug, y_test,
            x_smooth, x_smooth_aug, x_smooth_scaled)

X_train, X_train_scaled, X_train_aug, y_train, \
X_test, X_test_scaled, X_test_aug, y_test, \
x_smooth, x_smooth_aug, x_smooth_scaled = load_data()

#Evaluation Metrics
def calc_metrics(y_true, y_pred):
    """Calculate MSE and R2"""
    mse = np.mean((y_true - y_pred) ** 2)
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    return mse, r2

#Linear Fitting Methods
##1 Least Squares
def least_squares(X_tr, y_tr, X_te, y_te):
    w = np.linalg.inv(X_tr.T @ X_tr) @ X_tr.T @ y_tr
    tr_mse, tr_r2 = calc_metrics(y_tr, X_tr @ w)
    te_mse, te_r2 = calc_metrics(y_te, X_te @ w)
    return w, tr_mse, tr_r2, te_mse, te_r2

##2 Gradient Descent
def gradient_descent(X_tr, y_tr, X_te, y_te, lr=0.01, max_iter=50000, tol=1e-6):
    w = np.random.randn(X_tr.shape[1])
    tr_loss_hist, te_loss_hist = [], []
    for i in range(max_iter):
        y_tr_pred = X_tr @ w
        y_te_pred = X_te @ w
        tr_loss_hist.append(np.mean((y_tr - y_tr_pred)**2))
        te_loss_hist.append(np.mean((y_te - y_te_pred)**2))
        grad = 2 * X_tr.T @ (y_tr_pred - y_tr) / len(y_tr)
        w_new = w - lr * grad
        if np.linalg.norm(w_new - w) < tol: break
        w = w_new
    tr_mse, tr_r2 = calc_metrics(y_tr, X_tr @ w)
    te_mse, te_r2 = calc_metrics(y_te, X_te @ w)
    return w, tr_mse, tr_r2, te_mse, te_r2, tr_loss_hist, te_loss_hist, i+1

##3 Newton's Method
def newton_method(X_tr, y_tr, X_te, y_te, tol=1e-6):
    w = np.random.randn(X_tr.shape[1])
    tr_loss_hist, te_loss_hist = [], []
    iter_cnt = 0
    while True:
        y_tr_pred = X_tr @ w
        y_te_pred = X_te @ w
        tr_loss_hist.append(np.mean((y_tr - y_tr_pred)**2))
        te_loss_hist.append(np.mean((y_te - y_te_pred)**2))
        grad = -2 * X_tr.T @ (y_tr - y_tr_pred) / len(y_tr)
        hessian = 2 * X_tr.T @ X_tr / len(y_tr)
        w_new = w - np.linalg.inv(hessian) @ grad
        iter_cnt += 1
        if np.linalg.norm(w_new - w) < tol: break
        w = w_new
    tr_mse, tr_r2 = calc_metrics(y_tr, X_tr @ w)
    te_mse, te_r2 = calc_metrics(y_te, X_te @ w)
    return w, tr_mse, tr_r2, te_mse, te_r2, tr_loss_hist, te_loss_hist, iter_cnt

#Run Linear Methods
print("\n    Linear Fitting Results    ")
w_ls, ls_tr_mse, ls_tr_r2, ls_te_mse, ls_te_r2 = least_squares(X_train_aug, y_train, X_test_aug, y_test)
w_gd, gd_tr_mse, gd_tr_r2, gd_te_mse, gd_te_r2, gd_tr_loss, gd_te_loss, gd_iter = gradient_descent(X_train_aug, y_train, X_test_aug, y_test)
w_nt, nt_tr_mse, nt_tr_r2, nt_te_mse, nt_te_r2, nt_tr_loss, nt_te_loss, nt_iter = newton_method(X_train_aug, y_train, X_test_aug, y_test)

linear_summary = pd.DataFrame({
    'Method': ['Least Squares', 'Gradient Descent', 'Newton\'s Method'],
    'Train MSE': [ls_tr_mse, gd_tr_mse, nt_tr_mse],
    'Train R2': [ls_tr_r2, gd_tr_r2, nt_tr_r2],
    'Test MSE': [ls_te_mse, gd_te_mse, nt_te_mse],
    'Test R2': [ls_te_r2, gd_te_r2, nt_te_r2],
    'Iterations': [0, gd_iter, nt_iter]
})
print(linear_summary.round(4))

y_smooth_ls = x_smooth_aug @ w_ls
y_smooth_gd = x_smooth_aug @ w_gd
y_smooth_nt = x_smooth_aug @ w_nt

#Nonlinear: RBF Kernel Ridge Regression
def rbf_krr(X_tr, y_tr, X_te, y_te):
    """Train RBF KRR with grid search + convergence curves"""
    param_grid = {'alpha': [1e-3, 1e-2, 0.1, 1, 1], 'gamma': [0.1, 1, 5, 10, 50]}
    kr = GridSearchCV(KernelRidge(kernel='rbf'), param_grid, cv=5, scoring='neg_mean_squared_error')
    kr.fit(X_tr, y_tr)
    best_kr = kr.best_estimator_
    
    tr_mse, tr_r2 = calc_metrics(y_tr, best_kr.predict(X_tr))
    te_mse, te_r2 = calc_metrics(y_te, best_kr.predict(X_te))
    
    def conv_curve(model, X_tr, y_tr, X_te, y_te, steps=300):
        tr_loss, te_loss = [], []
        for i in range(1, steps+1):
            s = max(int(len(X_tr)*i/steps), 10)
            sub_model = KernelRidge(kernel='rbf', alpha=model.alpha, gamma=model.gamma)
            sub_model.fit(X_tr[:s], y_tr[:s])
            tr_loss.append(np.mean((sub_model.predict(X_tr)-y_tr)**2))
            te_loss.append(np.mean((sub_model.predict(X_te)-y_te)**2))
        return tr_loss, te_loss
    
    kr_tr_loss, kr_te_loss = conv_curve(best_kr, X_tr, y_tr, X_te, y_te)
    
    print("\n    RBF Kernel Ridge Regression Results    ")
    print(f"Optimal Params: alpha={best_kr.alpha:.4f}, gamma={best_kr.gamma:.4f}")
    print(f"Train MSE: {tr_mse:.4f} | Train R2: {tr_r2:.4f}")
    print(f"Test MSE: {te_mse:.4f} | Test R2: {te_r2:.4f}")
    return best_kr, tr_mse, tr_r2, te_mse, te_r2, kr_tr_loss, kr_te_loss


kr_model, kr_tr_mse, kr_tr_r2, kr_te_mse, kr_te_r2, kr_tr_loss, kr_te_loss = rbf_krr(
    X_train_scaled, y_train, X_test_scaled, y_test
)
y_smooth_kr = kr_model.predict(x_smooth_scaled)

# Visualization
##Fitting Plots
def plot_individual_fitting():
    """Generate separate fitting plots for train/test data of each method"""
    #1. Least Squares - Train Data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, c='lightblue', alpha=0.6, label='Train Data')
    plt.plot(x_smooth, y_smooth_ls, 'r-', lw=2, label='Least Squares Fit')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Label)')
    plt.title('Least Squares - Fitting on Train Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #2. Least Squares - Test Data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_test, y_test, c='orange', alpha=0.6, label='Test Data')
    plt.plot(x_smooth, y_smooth_ls, 'r-', lw=2, label='Least Squares Fit')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Label)')
    plt.title('Least Squares - Fitting on Test Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #3. Gradient Descent - Train Data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, c='lightblue', alpha=0.6, label='Train Data')
    plt.plot(x_smooth, y_smooth_gd, 'g-', lw=2, label='Gradient Descent Fit')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Label)')
    plt.title('Gradient Descent - Fitting on Train Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #4. Gradient Descent - Test Data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_test, y_test, c='orange', alpha=0.6, label='Test Data')
    plt.plot(x_smooth, y_smooth_gd, 'g-', lw=2, label='Gradient Descent Fit')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Label)')
    plt.title('Gradient Descent - Fitting on Test Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #5. Newton's Method - Train Data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, c='lightblue', alpha=0.6, label='Train Data')
    plt.plot(x_smooth, y_smooth_nt, 'b-', lw=2, label='Newton\'s Method Fit')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Label)')
    plt.title('Newton\'s Method - Fitting on Train Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #6. Newton's Method - Test Data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_test, y_test, c='orange', alpha=0.6, label='Test Data')
    plt.plot(x_smooth, y_smooth_nt, 'b-', lw=2, label='Newton\'s Method Fit')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Label)')
    plt.title('Newton\'s Method - Fitting on Test Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #7. RBF KRR - Train Data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, c='lightblue', alpha=0.6, label='Train Data')
    plt.plot(x_smooth, y_smooth_kr, 'r-', lw=2, label='RBF KRR Fit')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Label)')
    plt.title('RBF Kernel Ridge Regression - Fitting on Train Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #8. RBF KRR - Test Data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_test, y_test, c='orange', alpha=0.6, label='Test Data')
    plt.plot(x_smooth, y_smooth_kr, 'r-', lw=2, label='RBF KRR Fit')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Label)')
    plt.title('RBF Kernel Ridge Regression - Fitting on Test Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

##Convergence Plots
def plot_individual_convergence():
    """Generate separate convergence plots for train/test data of each method"""
    #1. Gradient Descent - Train Convergence
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(gd_tr_loss)), gd_tr_loss, 'g-', lw=2, label='Train Loss')
    plt.xlabel('Iterations')
    plt.ylabel('MSE (Mean Squared Error)')
    plt.title('Gradient Descent - Convergence on Train Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #2. Gradient Descent - Test Convergence
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(gd_te_loss)), gd_te_loss, 'orange', lw=2, label='Test Loss')
    plt.xlabel('Iterations')
    plt.ylabel('MSE (Mean Squared Error)')
    plt.title('Gradient Descent - Convergence on Test Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #3. Newton's Method - Train Convergence
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(nt_tr_loss)), nt_tr_loss, 'b-', lw=2, label='Train Loss')
    plt.xlabel('Iterations')
    plt.ylabel('MSE (Mean Squared Error)')
    plt.title('Newton\'s Method - Convergence on Train Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #4. Newton's Method - Test Convergence
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(nt_te_loss)), nt_te_loss, 'orange', lw=2, label='Test Loss')
    plt.xlabel('Iterations')
    plt.ylabel('MSE (Mean Squared Error)')
    plt.title('Newton\'s Method - Convergence on Test Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #5. RBF KRR - Train Convergence
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(kr_tr_loss)), kr_tr_loss, 'r-', lw=2, label='Train Loss')
    plt.xlabel('Training Steps')
    plt.ylabel('MSE (Mean Squared Error)')
    plt.title('RBF Kernel Ridge Regression - Convergence on Train Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    
    #6. RBF KRR - Test Convergence
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(kr_te_loss)), kr_te_loss, 'orange', lw=2, label='Test Loss')
    plt.xlabel('Training Steps')
    plt.ylabel('MSE (Mean Squared Error)')
    plt.title('RBF Kernel Ridge Regression - Convergence on Test Data')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

print("\n    Generating Separate Plots (Train/Test)    ")
plot_individual_fitting()
plot_individual_convergence()

#Final Summary
print("\n    Final All Methods Summary    ")
final_summary = pd.DataFrame({
    'Method': ['Least Squares', 'Gradient Descent', 'Newton\'s Method', 'RBF KRR'],
    'Train MSE': [ls_tr_mse, gd_tr_mse, nt_tr_mse, kr_tr_mse],
    'Train R2': [ls_tr_r2, gd_tr_r2, nt_tr_r2, kr_tr_r2],
    'Test MSE': [ls_te_mse, gd_te_mse, nt_te_mse, kr_te_mse],
    'Test R2': [ls_te_r2, gd_te_r2, nt_te_r2, kr_te_r2]
})
print(final_summary.round(4))

plt.ioff()
plt.show(block=True)