function auc=my_AUC(predict,output)
% Pairwise ROC AUC for prediction scores and binary ground-truth labels.
% Written by Luo Tingjin
% 2015.05.05

% Cut the labels into positive and negative set A and B
X = predict(output==1); Y = predict(output==0);

x=length(X); y = length(Y);

Xa = predict(output==1);
Xn = predict(output==0);
w=0;
for i=1:length(Xa)
    for j=1:length(Xn)
        if Xa(i) > Xn(j)
            w = w+1;
        elseif Xa(i)==Xn(j)
            w = w + 1/2;
        end
    end
end
auc = w/(length(Xa)*length(Xn)) ;
