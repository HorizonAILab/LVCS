function [y,F]=predict_labels(Xte, W, b, A)
% Predict class labels and scores for LVCS.
nClass = length(b{1});
nSmp = size(Xte{1},2);
en = ones(nSmp,1);
F = zeros(nClass, nSmp);
nViews = length(Xte);

A_cell = mat2cell(A, [size(A,1)], ones(1, nViews));
F_cell = cellfun(@(x, y, z, ia) bsxfun(@times,ia,y'*x + z*en'), Xte, W, b, A_cell, 'UniformOutput', false);
for iv =1:nViews
    F = F + F_cell{iv};
end
F = exp(F) ./ sum(exp(F), 1);
[~,y] = max(F,[],1);
y = y';
