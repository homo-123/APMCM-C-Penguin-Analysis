
%% =========================================================
%  APMCM C题 第一题：企鹅鸣叫声学分析
%  核心模型：
%  1. 数据预处理及声学特征构造
%  2. 描述性统计与可视化
%  3. Kruskal-Wallis + Dunn-Holm
%  4. PERMANOVA
%  5. 三分类模型
%  6. flat/mod 双通道判别
%% =========================================================

clc; clear; close all;
rng(2026);

%% 1. 读取数据

T = readtable('C:\Users\Hundred\Documents\Data01_AfricanPenguins_seasurface_calls_acoustics.csv');
Y = lower(strtrim(string(T.CallType)));

classes = ["flat","mod","tv"];

%% 2. 数据预处理及特征构造

% 原始共同特征
features = {'Duration','F01','Fpeak',...
            'Q25','Q50','Q75'};

% 构造衍生特征
T.BW = T.Q75-T.Q25;

T.SK = ((T.Q75-T.Q50)-(T.Q50-T.Q25))./T.BW;

T.HR = T.Fpeak./T.F01;

% 完整共同特征集
features = [features,{'BW','SK','HR'}];

X = T{:,features};

% 只删除共同特征存在缺失的样本
valid = all(isfinite(X),2);

X = X(valid,:);
Y = Y(valid);
T = T(valid,:);

fprintf('有效样本数：%d\n',length(Y));

%% 3. 描述性统计

Result = table();

for i = 1:length(features)

    x = T.(features{i});

    for j = 1:3

        a = x(Y==classes(j));

        if isempty(a), continue; end

        row = table(string(features{i}),classes(j),...
            length(a),median(a),...
            prctile(a,25),prctile(a,75),...
            'VariableNames',{'Feature','Type','N',...
            'Median','Q25','Q75'});

        Result = [Result;row];

    end
end

disp('===== 描述性统计 =====');
disp(Result);

%% 4. 可视化：箱线图

for i = 1:length(features)

    figure;

    boxplot(T.(features{i}),Y);

    title(features{i});
    xlabel('Call Type');
    ylabel(features{i});
    grid on;

end

%% 5. Kruskal-Wallis + Dunn-Holm

KW = table();

Dunn = table();

for i = 1:length(features)

    x = T.(features{i});

    [p,tbl] = kruskalwallis(x,Y,'off');

    H = tbl{2,5};

    row = table(string(features{i}),H,p,...
        'VariableNames',{'Feature','H','PValue'});

    KW = [KW;row];

    % 两两比较：Dunn检验
    D = dunnTest(x,Y,classes);

    D.Feature = repmat(string(features{i}),height(D),1);

    Dunn = [Dunn;D];

end

disp('===== Kruskal-Wallis =====');
disp(KW);

disp('===== Dunn-Holm =====');
disp(Dunn);

%% 6. PERMANOVA

% 标准化共同特征
Z = zscore(X);

% 如果有日期，按日期限制置换
if ismember('Date',T.Properties.VariableNames)
    dateGroup = string(T.Date);
else
    dateGroup = repmat("all",height(T),1);
end

[F,pPerm] = myPERMANOVA(Z,Y,dateGroup,9999);

fprintf('\nPERMANOVA F = %.4f\n',F);
fprintf('PERMANOVA p = %.6f\n',pPerm);

%% 7. 三分类模型：线性逻辑回归

% 使用分层五折交叉验证
cv = cvpartition(categorical(Y),'KFold',5);

pred = strings(length(Y),1);

for k = 1:cv.NumTestSets

    tr = training(cv,k);
    te = test(cv,k);

    % 训练集标准化
    mu = mean(X(tr,:),1);
    sd = std(X(tr,:),0,1);
    sd(sd==0) = 1;

    Xtr = (X(tr,:)-mu)./sd;
    Xte = (X(te,:)-mu)./sd;

    % 多分类逻辑回归
    learner = templateLinear('Learner','logistic');

    model = fitcecoc(Xtr,categorical(Y(tr)),...
        'Learners',learner);

    pred(te) = string(predict(model,Xte));

end

%% 8. 三分类评价

C = confusionmat(categorical(Y),...
    categorical(pred,'Ordinal',false),...
    'Order',categorical(classes));

Accuracy = sum(diag(C))/sum(C(:));

Recall = diag(C)./sum(C,2);

MacroF1 = 0;

Precision = diag(C)./max(sum(C,1)',1);

F1 = 2*Precision.*Recall./max(Precision+Recall,eps);

MacroF1 = mean(F1);

fprintf('\n===== 三分类结果 =====\n');
disp(C);

fprintf('Accuracy = %.4f\n',Accuracy);
fprintf('Macro-F1 = %.4f\n',MacroF1);

figure;
confusionchart(C,classes);
title('Three-Class Classification');

%% 9. 双通道：flat与mod分类

idx = Y~="tv";

X2 = X(idx,:);
Y2 = Y(idx);

cv2 = cvpartition(categorical(Y2),'KFold',5);

pred2 = strings(length(Y2),1);

for k = 1:cv2.NumTestSets

    tr = training(cv2,k);
    te = test(cv2,k);

    mu = mean(X2(tr,:),1);
    sd = std(X2(tr,:),0,1);
    sd(sd==0) = 1;

    Xtr = (X2(tr,:)-mu)./sd;
    Xte = (X2(te,:)-mu)./sd;

    model = fitclinear(Xtr,categorical(Y2(tr)),...
        'Learner','logistic');

    pred2(te) = string(predict(model,Xte));

end

C2 = confusionmat(categorical(Y2),...
    categorical(pred2),...
    'Order',categorical(["flat","mod"]));

fprintf('\n===== flat/mod 分类 =====\n');
disp(C2);

figure;
confusionchart(C2,["flat","mod"]);
title('Flat vs Mod');


%% 10. 双声结构分析

% 将F02转换为数值型
% 无法转换的文本会变成NaN

T.F02 = str2double(string(T.F02));

fprintf('\n===== F02有效记录数 =====\n');

for i = 1:3

    x = T.F02(Y==classes(i));

    validCount = sum(isfinite(x));

    fprintf('%s: %d\n',...
        classes(i),validCount);

end

%% 11. 导出结果

if ~exist('Q1_Results','dir')
    mkdir('Q1_Results');
end

writetable(Result,'Q1_Results/Statistics.xlsx');
writetable(KW,'Q1_Results/KW.xlsx');
writetable(Dunn,'Q1_Results/Dunn.xlsx');

fprintf('\n第一题核心分析完成！\n');


%% =========================================================
% 局部函数
%% =========================================================

function D = dunnTest(x,y,classes)

    n = length(x);
    r = tiedrank(x);

    [~,~,ic] = unique(x);
    counts = accumarray(ic,1);

    V = n*(n+1)/12 - ...
        sum(counts.^3-counts)/(12*(n-1));

    pairs = nchoosek(1:3,2);

    P = zeros(3,1);
    Z = zeros(3,1);

    A = strings(3,1);
    B = strings(3,1);

    for i = 1:3

        a = pairs(i,1);
        b = pairs(i,2);

        ia = y==classes(a);
        ib = y==classes(b);

        na = sum(ia);
        nb = sum(ib);

        z = (mean(r(ia))-mean(r(ib)))...
            /sqrt(V*(1/na+1/nb));

        Z(i) = z;
        P(i) = erfc(abs(z)/sqrt(2));

        A(i) = classes(a);
        B(i) = classes(b);

    end

    [ps,order] = sort(P);

    adj = zeros(3,1);
    running = 0;

    for i = 1:3

        running = max(running,...
            min(1,(4-i)*ps(i)));

        adj(order(i)) = running;

    end

    D = table(A,B,Z,P,adj,...
        'VariableNames',{'Group1','Group2',...
        'Z','PValue','HolmP'});

end


function [F,p] = myPERMANOVA(X,Y,Date,B)

    n = size(X,1);
    classes = unique(Y);
    k = length(classes);

    grand = mean(X,1);

    SST = sum(sum((X-grand).^2));

    SSW = 0;

    for i = 1:k

        idx = Y==classes(i);
        center = mean(X(idx,:),1);

        SSW = SSW+sum(sum((X(idx,:)-center).^2));

    end

    SSB = SST-SSW;

    F = (SSB/(k-1))/(SSW/(n-k));

    count = 0;

    dates = unique(Date);

    for b = 1:B

        yp = Y;

        for j = 1:length(dates)

            idx = find(Date==dates(j));

            yp(idx) = yp(idx(randperm(length(idx))));

        end

        sw = 0;

        for i = 1:k

            idx = yp==classes(i);
            center = mean(X(idx,:),1);

            sw = sw+sum(sum((X(idx,:)-center).^2));

        end

        fb = ((SST-sw)/(k-1))/(sw/(n-k));

        count = count+(fb>=F);

    end

    p = (count+1)/(B+1);

end

%% 检查Fpeak和HR分布

figure;

subplot(1,2,1);
boxplot(T.Fpeak,Y);
title('Fpeak Distribution');
xlabel('Call Type');
ylabel('Fpeak');
grid on;

subplot(1,2,2);
boxplot(T.HR,Y);
title('HR Distribution');
xlabel('Call Type');
ylabel('HR');
grid on;

figure;

gscatter(T.F01,T.Fpeak,Y);

xlabel('F01');
ylabel('Fpeak');
title('Fpeak vs F01');
legend('Location','best');
grid on;

