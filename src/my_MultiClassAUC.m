function mean_auc = my_MultiClassAUC(Multipredict, Multioutput)
% Mean one-vs-rest ROC AUC across classes with both positive and negative samples.
% Multipredict and Multioutput are N-by-C ground-truth indicators and scores.
% Written by Luo Tingjin
% 2015.05.05
% Edited in 21 Nov. 2025

[N,C]  = size(Multioutput);
[N,C1] = size(Multipredict);
if C1 < C
    Multipredict(:,C1+1:C) = 0;
end

if C < C1
    Multioutput(:, C+1:C1) = 0;
end

auc_all = nan(C1, 1);

for i = 1:C1
    curr_GT = Multipredict(:, i);
    curr_Score = Multioutput(:, i);

    has_valid_GT = any(curr_GT == 1) && any(curr_GT == 0);

    if has_valid_GT
        auc_all(i) = my_AUC(curr_Score, curr_GT);
    end
end

mean_auc = mean(auc_all, 'omitnan');
