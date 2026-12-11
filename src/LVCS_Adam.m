function [A, W, b, M, obj] = LVCS_Adam(Xtr, Ytr, gamma, lambda, options)
% Objective Function: min_{A,W,b} sum_c ||sum_v a_c^v * f_v(x) - z_c||^2 + gamma*sum_v||W_v||^2 + lambda*||A||^2
% s.t. a_c >= 0, 1'a_c = 1,  z_c = y_c + t_c .* m_c,  m_c = max(t_c .* y_hat_c - y_c, 0)

if ~exist('options', 'var') || isempty(options)
    options = struct();
end

if ~isfield(options, 'lr')
    options.lr = 0.005;
end

if ~isfield(options, 'lr_min')
    options.lr_min = 1e-5;
end

if ~isfield(options, 'batch_size')
    options.batch_size = 64;
end

if ~isfield(options, 'max_epoch')
    options.max_epoch = 50;
end

if ~isfield(options, 'beta1')
    options.beta1 = 0.9;
end
if ~isfield(options, 'beta2')
    options.beta2 = 0.999;
end

if ~isfield(options, 'epsilon')
    options.epsilon = 1e-8;
end

nViews = length(Xtr);
[nClass, nSmp] = size(Ytr);

% X_v <- [X_v; 1'], W_v' * X_v = W_orig' * X_v + b_v
dims = zeros(1, nViews);
for v = 1:nViews
    Xtr{v} = [Xtr{v}; ones(1, nSmp)];
    dims(v) = size(Xtr{v}, 1);
end

% T(c,i) = +1 if y_ci = 1, else -1
T = -ones(nClass, nSmp);
for i = 1:nClass
    T(i, Ytr(i, :) == 1) = 1;
end

% Initialize
A = ones(nClass, nViews) / nViews;
W = cell(1, nViews);
for v = 1:nViews
    [W_lsr, b_lsr] = least_squares_regression(Xtr{v}(1:end-1, :), Ytr, gamma);
    W{v} = [W_lsr; b_lsr'];
end

% Adam states for W
mW = cell(1, nViews);
vW = cell(1, nViews);
for v = 1:nViews
    mW{v} = zeros(dims(v), nClass);
    vW{v} = zeros(dims(v), nClass);
end

obj = zeros(options.max_epoch, 1);
num_batches = ceil(nSmp / options.batch_size);
lr_init = options.lr;
step_count = 0;

fprintf('Starting Training...\n');

for epoch = 1:options.max_epoch
    curr_lr = options.lr_min + 0.5 * (lr_init - options.lr_min) * ...
        (1 + cos(pi * (epoch - 1) / options.max_epoch));

    perm = randperm(nSmp);

    % Step 1: Minibatch updates for W.
    for b_idx = 1:num_batches
        idx_start = (b_idx - 1) * options.batch_size + 1;
        idx_end = min(b_idx * options.batch_size, nSmp);
        batch_indices = perm(idx_start:idx_end);
        curr_bs = length(batch_indices);

        Y_batch = Ytr(:, batch_indices);
        T_batch = T(:, batch_indices);

        Preds_views = cell(1, nViews);
        Y_pred = zeros(nClass, curr_bs);
        for v = 1:nViews
            X_batch = Xtr{v}(:, batch_indices);
            Preds_views{v} = W{v}' * X_batch;
            Y_pred = Y_pred + bsxfun(@times, A(:, v), Preds_views{v});
        end

        M_batch = max(T_batch .* Y_pred - Y_batch, 0);
        Z_batch = Y_batch + T_batch .* M_batch;
        Residual = Y_pred - Z_batch;

        step_count = step_count + 1;
        local_opts = options;
        local_opts.lr = curr_lr;
        for v = 1:nViews
            X_batch = Xtr{v}(:, batch_indices);
            weighted_res = bsxfun(@times, Residual, A(:, v));
            grad_W = 2 * (X_batch * weighted_res') / curr_bs;

            reg_W = W{v};
            reg_W(end, :) = 0;
            grad_W = grad_W + 2 * gamma * reg_W / options.batch_size;

            [W{v}, mW{v}, vW{v}] = adam_update(W{v}, grad_W, mW{v}, vW{v}, step_count, local_opts);
        end
    end

    % Step 2: Update M.
    Preds_views_full = cell(1, nViews);
    Y_pred_full = zeros(nClass, nSmp);
    for v = 1:nViews
        Preds_views_full{v} = W{v}' * Xtr{v};
        Y_pred_full = Y_pred_full + bsxfun(@times, A(:, v), Preds_views_full{v});
    end
    M = max(T .* Y_pred_full - Ytr, 0);
    Z_full = Ytr + T .* M;

    % Step 3: Update A.
    for c = 1:nClass
        z_c = Z_full(c, :)';
        E_c = zeros(nSmp, nViews);
        for v = 1:nViews
            E_c(:, v) = Preds_views_full{v}(c, :)' - z_c;
        end

        Hess = E_c' * E_c + lambda * eye(nViews);
        Hess = (Hess + Hess') / 2; % Matrix Symmetrization
        A(c, :) = Simplex_PGD(Hess, A(c, :)');
    end

    % Objective
    Y_pred_full = zeros(nClass, nSmp);
    for v = 1:nViews
        Y_pred_full = Y_pred_full + bsxfun(@times, A(:, v), Preds_views_full{v});
    end
    M = max(T .* Y_pred_full - Ytr, 0);
    Z_obj = Ytr + T .* M;

    obj(epoch) = sum(sum((Y_pred_full - Z_obj).^2));
    for v = 1:nViews
        w_no_bias = W{v}(1:end-1, :);
        obj(epoch) = obj(epoch) + gamma * sum(sum(w_no_bias.^2));
    end
    obj(epoch) = obj(epoch) + lambda * sum(sum(A.^2));

    if rem(epoch, 10) == 0 || epoch == 1
        fprintf('Epoch %d/%d, Obj: %.4f, LR: %.6f\n', ...
            epoch, options.max_epoch, obj(epoch), curr_lr);
    end

    if epoch > 10
        rel_obj = abs((obj(epoch) - obj(epoch - 1)) / obj(epoch - 1));
        if rel_obj < 1e-6
            obj = obj(1:epoch);
            break;
        end
    end
end

% Separate W and b
b = cell(1, nViews);
for v = 1:nViews
    b{v} = W{v}(end, :)';
    W{v} = W{v}(1:end-1, :);
end

end

function [theta_new, m_new, v_new] = adam_update(theta, grad, m, v, t, opts)
m_new = opts.beta1 * m + (1 - opts.beta1) * grad;
v_new = opts.beta2 * v + (1 - opts.beta2) * (grad.^2);
m_hat = m_new / (1 - opts.beta1^t);
v_hat = v_new / (1 - opts.beta2^t);
theta_new = theta - opts.lr * m_hat ./ (sqrt(v_hat) + opts.epsilon);
end

%% ---------------------------------------------------------
%  Solver: One Projected Gradient Step on the Simplex
%  Problem: min a'Ha  s.t. sum(a)=1, a>=0
%  ---------------------------------------------------------
function a = Simplex_PGD(H, a_init)
% One projected-gradient step with eta = 1/L, L = 2*lambda_max(H).
% lambda > 0 makes H positive definite, so L is strictly positive.
L = 2 * max(eig(H));
a = EuclideanProjectionSimplex(a_init - (2 / L) * (H * a_init));
a = a';
end

%% ---------------------------------------------------------
%  Helper: Euclidean Projection onto Simplex
%  Ref: Duchi et al. ICML 2008
%  ---------------------------------------------------------
function w = EuclideanProjectionSimplex(v)
n = length(v);
if n == 1
    w = 1;
    return;
end

% Sorted v
[u, ~] = sort(v, 'descend');
cssv = cumsum(u);
rho = find(u .* (1:n)' > (cssv - 1), 1, 'last');
theta = (cssv(rho) - 1) / rho;
w = max(v - theta, 0);
end

%% ---------------------------------------------------------
%  least_squares_regression
%  ---------------------------------------------------------
function [W, b] = least_squares_regression(X, Y, gamma)
[dim, N] = size(X);

XMean = mean(X, 2);
XX = bsxfun(@minus, X, XMean);

YMean = mean(Y, 2);
YY = bsxfun(@minus, Y, YMean);

if dim < N
    t0 = XX * XX' + gamma * eye(dim);
    W = t0 \ (XX * YY');
else
    t0 = XX' * XX + gamma * eye(N);
    W = XX * (t0 \ YY');
end

b = YMean - W' * XMean;
end
