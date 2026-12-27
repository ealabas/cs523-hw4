import numpy as np


def softmax_loss_and_grad(W, X, y, reg):
    N = X.shape[0]

    # compute class scores
    scores = X @ W

    # subtract maximum score for numerical stability
    scores -= np.max(scores, axis=1, keepdims=True)

    # compute softmax probabilities
    exp_scores = np.exp(scores)
    sum_exp = np.sum(exp_scores, axis=1, keepdims=True)
    probs = exp_scores / sum_exp

    # compute cross entropy loss
    log_probs = scores - np.log(sum_exp)
    loss = -np.mean(log_probs[np.arange(N), y])

    # add l2 regularization
    loss += reg * np.sum(W ** 2)

    # compute gradient with respect to scores
    dscores = probs.copy()
    dscores[np.arange(N), y] -= 1
    dscores /= N

    # compute gradient with respect to weights
    dW = X.T @ dscores

    # add regularization gradient
    dW += 2 * reg * W

    return loss, dW


def numeric_gradient(loss_fn, W, eps=1e-5):
    grad = np.zeros_like(W, dtype=float)

    # iterate over each weight
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):

            # add a small offset to the weights
            W_plus = W.copy()
            W_minus = W.copy()

            W_plus[i, j] += eps
            W_minus[i, j] -= eps

            # compute loss in both directions
            loss_plus = loss_fn(W_plus)
            loss_minus = loss_fn(W_minus)

            # centered finite difference
            grad[i, j] = (loss_plus - loss_minus) / (2 * eps)

    return grad


def train_sgd_momentum(X_train, y_train, lr=1e-1, reg=1e-3, 
rho=0.9, batch_size=32, num_steps=300, seed=42):

    rng = np.random.default_rng(seed)

    N, D = X_train.shape
    C = np.max(y_train) + 1

    # initialize weights and velocity
    W = 1e-3 * rng.standard_normal((D, C))
    v = np.zeros_like(W)

    loss_history = []

    for t in range(num_steps):

        # select a random minibatch
        indices = rng.choice(N, size=min(batch_size, N), replace=False)

        X_batch = X_train[indices]
        y_batch = y_train[indices]

        # compute loss and gradient
        loss, dW = softmax_loss_and_grad(W, X_batch, y_batch, reg)
        loss_history.append(loss)

        # cosine learning rate decay
        lr_t = 0.5 * lr * (1 + np.cos(t * np.pi / num_steps))

        # update velocity and weights
        v = rho * v + dW
        W -= lr_t * v

    return W, loss_history


def tune_hyperparameters(X_train, y_train, X_val, y_val, lrs, regs):

    best_W = None
    best_params = None
    best_val_acc = -np.inf

    for lr in lrs:
        for reg in regs:

            # train with current parameters
            W, loss_history = train_sgd_momentum(
                X_train, y_train, lr=lr, reg=reg
            )

            # skip divergent runs
            if not np.all(np.isfinite(W)) or not np.all(np.isfinite(loss_history)):
                continue

            # compute validation accuracy
            val_scores = X_val @ W
            val_predictions = np.argmax(val_scores, axis=1)
            val_acc = np.mean(val_predictions == y_val)

            print(f"lr: {lr:<6} reg: {reg:<8} val_acc: {val_acc:.2%}")

            # selecting the first model in case of a tie
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = {"lr": lr, "reg": reg}
                best_W = W.copy()

    return best_W, best_params, best_val_acc
