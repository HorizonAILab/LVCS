function [A, W, b, M, obj, acc, auc] = LVCS(Xtr, Ytr, gamma, lambda, maxIter, Xte, gndte, ~)

% The optional ninth input is unused; thresholding is disabled.

if ~exist('maxIter', 'var')
    maxIter = 50;
end



track_metrics = exist('Xte', 'var') && ~isempty(Xte);
nViews = length(Xtr);

[nClass, nSmp] = size(Ytr); % nClass=C, nSmp=n
[~, gndtr] = max(Ytr', [], 2);

dims = zeros(1, nViews);
for v = 1:nViews
    dims(v) = size(Xtr{v}, 1); % d_v
end
total_dim = sum(dims); % d_t = sum(d_v)

% prepare Encode Matrix T, nClass*nSmp
T = -ones(nClass, nSmp);
for i = 1:nClass
    T(i, Ytr(i, :) == 1) = 1;
end

% Initialize
A = rand(nClass, nViews);
A = bsxfun(@rdivide, A, sum(A, 2));

M = zeros(nClass, nSmp);
[W, b] = deal(cell(1, nViews));

for v = 1:nViews
    [W{v}, b{v}] = least_squares_regression(Xtr{v}, Ytr, gamma);
end

obj = zeros(maxIter, 1);
if track_metrics
    acc = zeros(maxIter, 2); % train; test
    auc = zeros(maxIter, 2);
else
    acc = [];
    auc = [];
end

% Main Optimization Loop
for iter = 1:maxIter
    current_obj = 0;

    % Step 1: Fix A & W, update M
    % Objective: min || b_c - m_c ||^2
    tmpY = zeros(nClass, nSmp);
    for iv = 1:nViews
        pred_v = W{iv}' * Xtr{iv} + b{iv};
        tmpY = tmpY + bsxfun(@times, A(:, iv), pred_v);
    end

    M = bsxfun(@max, bsxfun(@times, T, tmpY) - Ytr, 0);
    Z = Ytr + bsxfun(@times, T, M); % nClass * nSample

    % Step 2: Fix A & M, update W & b
    for ic = 1:nClass
        z_c = Z(ic, :)'; % nSmp x 1
        z_c_mean = mean(z_c);
        z_c_centered = z_c - z_c_mean;

        % X_tilde = [a1*X1; a2*X2; ...]
        X_tilde = zeros(total_dim, nSmp);
        idx = 0;
        for iv = 1:nViews
            X_tilde(idx+1 : idx+dims(iv), :) = A(ic, iv) * Xtr{iv};
            idx = idx + dims(iv);
        end

        % Center features
        X_tilde_mean = mean(X_tilde, 2);
        X_tilde_centered = bsxfun(@minus, X_tilde, X_tilde_mean);

        % w = (XX' + gamma I)^-1 * Xz, no intercept term
        if total_dim < nSmp
            constr = gamma * eye(total_dim);
            t0 = X_tilde_centered * X_tilde_centered' + constr;
            t0 = (t0 + t0') / 2;
            w_weights = t0 \ (X_tilde_centered * z_c_centered);
        else
            % Woodbury
            t0 = X_tilde_centered' * X_tilde_centered + gamma * eye(nSmp);
            t0 = (t0 + t0') / 2;
            w_weights = X_tilde_centered * (t0 \ z_c_centered);
        end

        % Loss_W = gamma * ||w||^2
        current_obj = current_obj + gamma * (w_weights' * w_weights);

        idx = 0;
        for iv = 1:nViews
            W_cv = w_weights(idx+1 : idx+dims(iv));
            W{iv}(:, ic) = W_cv;

            X_v_mean = mean(Xtr{iv}, 2);
            b{iv}(ic) = z_c_mean - W_cv' * X_v_mean;

            idx = idx + dims(iv);
        end
    end

    % Step 3: Fix M & W, update A
    % Objective: min || e_c * a_c ||^2 + lambda * ||a_c||^2

    for ic = 1:nClass
        z_c = Z(ic, :)'; % n * 1

        % e_c^{(v)} = (X^{(v)})^T * W_c^{(v)} - z_c
        E_c = zeros(nSmp, nViews);

        for iv = 1:nViews
            % Pred_v: (X^{(v)})^T * W_c^{(v)} + b
            % Shape: n * 1
            pred_v = Xtr{iv}' * W{iv}(:,ic) + b{iv}(ic);
            E_c(:, iv) = pred_v - z_c;
        end
        % P_c = e_c^T * e_c + lambda * I
        Hess = E_c' * E_c + lambda * eye(nViews); % Views * Views
        Hess = (Hess + Hess') / 2; % Matrix Symmetrization

        % Input a_init Shape: V * 1
        A(ic, :) = Simplex_PGD(Hess, A(ic, :)');

        current_obj = current_obj + A(ic, :) * Hess * A(ic, :)';
    end

    % Convergence Check
    obj(iter) = current_obj;

    % Per-epoch accuracy and AUC
    if track_metrics
        [y_tr, F_tr] = predict_labels(Xtr, W, b, A);
        Y_tr = OnehotLabel(gndtr);
        acc(iter, 1) = sum(y_tr == gndtr) / length(gndtr);
        auc(iter, 1) = my_MultiClassAUC(Y_tr, F_tr');

        [y_te, F_te] = predict_labels(Xte, W, b, A);
        Y_te = OnehotLabel(gndte);
        acc(iter, 2) = sum(y_te == gndte) / length(gndte);
        auc(iter, 2) = my_MultiClassAUC(Y_te, F_te');
    end

    if iter > 1
        diff = abs((obj(iter) - obj(iter - 1)) / obj(iter - 1));
        if diff < 1e-6 && iter > 10
            break;
        end
    end
end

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
    % Primal Form
    t0 = XX * XX' + gamma * eye(dim);
    W = t0 \ (XX * YY');
else
    % Dual Form
    t0 = XX' * XX + gamma * eye(N);
    W = XX * (t0 \ YY');
end

% b = mean(Y) - W' * mean(X)
b = YMean - W' * XMean;
end
