function Y = OnehotLabel(gnd, nClass)
% Convert class labels to one-hot rows.
% gnd: nSmp*1, {1,...,C}
% Y: nSmp*C, {0,1}

if nargin < 2
    nClass = length(unique(gnd));
end

nSmp = length(gnd);
Y = zeros(nSmp, nClass);

for ic = 1:nClass
    ind = find(gnd == ic);
    Y(ind, ic) = 1;
end
