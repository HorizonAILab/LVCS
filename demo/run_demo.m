dataset = 'expert_views_data';
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, 'src'));
load(fullfile(root, 'datasets', [dataset '.mat']), 'X', 'gnd');

train_ratio_set = [0.1 0.3 0.5 0.7 0.9];
CV_Folds = 10;
maxIter = 30;
gamma_set = [0.01, 0.1, 1, 10, 100];
lambda_set = [10, 100, 500, 1000, 10000];

solvers = {@LVCS, @LVCS_Adam};
Y = OnehotLabel(gnd);
Xtr = cell(size(X));
Xte = cell(size(X));
opt_gamma = zeros(size(train_ratio_set));
opt_lambda = zeros(size(train_ratio_set));
cvAcc = cell(size(train_ratio_set));
cvAUC = cell(size(train_ratio_set));

rng(1);
fold = crossvalind('Kfold', gnd, CV_Folds);

for id_ratio = 1:length(train_ratio_set)
    train_ratio = train_ratio_set(id_ratio);
    train = fold <= ceil(CV_Folds * train_ratio);
    test = ~train;

    for v = 1:numel(X)
        [Z, mu, sigma] = zscore(X{v}(train, :));
        Xtr{v} = Z';
        Xte{v} = ((X{v}(test, :) - mu) ./ sigma)';
    end

    [opt_gamma(id_ratio), opt_lambda(id_ratio), cvAcc{id_ratio}, cvAUC{id_ratio}] = ...
        CVtest(Xtr, gnd(train), gamma_set, lambda_set, CV_Folds, maxIter);

    for k = 1:numel(solvers)
        [A, W, b] = solvers{k}(Xtr, Y(train, :)', opt_gamma(id_ratio), opt_lambda(id_ratio));
        [labels, scores] = predict_labels(Xte, W, b, A);
        acc = mean(labels == gnd(test));
        auc = my_MultiClassAUC(Y(test, :), scores');
        fprintf('Train %.0f%%  %s  ACC %.4f  AUC %.4f\n', ...
            100 * train_ratio, func2str(solvers{k}), acc, auc);
    end
end

function [opt_gamma, opt_lambda, cvAcc, cvAUC] = CVtest( ...
    X, gnd, gamma_set, lambda_set, CV_Folds, maxIter)
cvAcc = zeros(length(gamma_set), length(lambda_set), CV_Folds);
cvAUC = zeros(length(gamma_set), length(lambda_set), CV_Folds);

ind_split = crossvalind('Kfold', gnd, CV_Folds);

for sp_ind = 1:CV_Folds
    test_ind = (ind_split == sp_ind);
    train_ind = ~test_ind;
    gnd_tr = gnd(train_ind);
    gnd_te = gnd(test_ind);
    Xtr = cellfun(@(x) x(:, train_ind), X, 'UniformOutput', false);
    Xte = cellfun(@(x) x(:, test_ind), X, 'UniformOutput', false);
    Ytr = OnehotLabel(gnd_tr);
    Yte = OnehotLabel(gnd_te);

    for id_gamma = 1:length(gamma_set)
        for id_lambda = 1:length(lambda_set)
            [A, W, b] = LVCS(Xtr, Ytr', gamma_set(id_gamma), lambda_set(id_lambda), maxIter);
            [ypre, F] = predict_labels(Xte, W, b, A);
            cvAcc(id_gamma, id_lambda, sp_ind) = sum(ypre == gnd_te) / length(gnd_te);
            cvAUC(id_gamma, id_lambda, sp_ind) = my_MultiClassAUC(Yte, F');
        end
    end
end

cvAcc_mean = mean(cvAcc, 3);
cvAUC_mean = mean(cvAUC, 3);
[~, best_ind] = max(cvAcc_mean(:) + cvAUC_mean(:));
[ind_row, ind_col] = ind2sub(size(cvAUC_mean), best_ind);
opt_gamma = gamma_set(ind_row);
opt_lambda = lambda_set(ind_col);
end
