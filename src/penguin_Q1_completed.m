%% APMCM 2026 C题 - 第一问：非洲企鹅鸣叫声学特征分析
% 数据文件：Data01_AfricanPenguins_seasurface_calls_acoustics.csv
% 运行方式：直接运行本脚本，在弹窗中选择 Data01 CSV 文件
% 输出：当前目录下的 Q1_Results 文件夹
%
% 重要的数据结构：
% 1) 共108条记录：flat=44, mod=40, tv=24
% 2) PulseRate：flat类没有观测值，因此仅比较 mod 与 tv
% 3) F02：仅 tv 类有观测值，因此仅对 tv 类作描述统计
% 4) 三分类模型不使用 PulseRate 和 F02，避免因结构性缺失导致样本偏差

clc; clear; close all;
rng(2026);

%% 1. 读取数据
[file,path] = uigetfile('*.csv','选择 Data01 声学数据');
if isequal(file,0)
    error('未选择数据文件，程序终止。');
end

Traw = readtable(fullfile(path,file));
required = {'Date','CallType','Duration','F01','F02','Fpeak', ...
            'Q25','Q50','Q75','PulseRate'};
missingColumns = setdiff(required,Traw.Properties.VariableNames);
if ~isempty(missingColumns)
    error('数据缺少必要字段：%s',strjoin(missingColumns,', '));
end

Yraw = lower(strtrim(string(Traw.CallType)));
classes = ["flat","mod","tv"];

if any(~ismember(Yraw,classes))
    error('CallType中存在非预期类别，请检查数据。');
end

fprintf('\n===== 数据基本情况 =====\n');
fprintf('总样本数：%d\n',height(Traw));
for j = 1:numel(classes)
    fprintf('%s：%d\n',classes(j),sum(Yraw==classes(j)));
end

%% 2. 构造声学特征
% F02与PulseRate存在类别结构性缺失，不能放入共同三分类特征集
Traw.BW = Traw.Q75 - Traw.Q25;
Traw.SK = ((Traw.Q75-Traw.Q50) - (Traw.Q50-Traw.Q25)) ./ Traw.BW;
Traw.HR = Traw.Fpeak ./ Traw.F01;

% 共同特征：所有类别均有定义
features = {'Duration','F01','Fpeak','Q25','Q50','Q75','BW','SK','HR'};

% 检查共同特征缺失
Xall = Traw{:,features};
valid = all(isfinite(Xall),2);
T = Traw(valid,:);
Y = Yraw(valid);
X = T{:,features};

fprintf('\n共同特征完整样本数：%d\n',numel(Y));
fprintf('因共同特征缺失剔除样本数：%d\n',height(Traw)-height(T));

%% 3. 描述性统计（各指标独立处理缺失）
Result = table();
allFeatures = [features,{'PulseRate'}];

for i = 1:numel(allFeatures)
    fname = allFeatures{i};
    x = Traw.(fname);

    % PulseRate只对mod和tv进行比较；flat没有该指标
    if strcmp(fname,'PulseRate')
        useClasses = ["mod","tv"];
    else
        useClasses = classes;
    end

    for j = 1:numel(useClasses)
        idx = (Yraw==useClasses(j)) & isfinite(x);
        a = x(idx);
        if isempty(a), continue; end

        row = table(string(fname),useClasses(j),numel(a), ...
            mean(a),std(a),median(a),prctile(a,25),prctile(a,75), ...
            'VariableNames',{'Feature','CallType','N','Mean','Std', ...
            'Median','Q25','Q75'});
        Result = [Result;row]; %#ok<AGROW>
    end
end

disp('===== 描述性统计 =====');
disp(Result);

%% 4. F02双声结构：仅TV类
f02 = Traw.F02;
if ~isnumeric(f02)
    f02 = str2double(string(f02));
end
idxTV = (Yraw=="tv") & isfinite(f02);
F02Summary = table(sum(idxTV),mean(f02(idxTV)),median(f02(idxTV)), ...
    std(f02(idxTV)),prctile(f02(idxTV),25),prctile(f02(idxTV),75), ...
    'VariableNames',{'N','Mean','Median','Std','Q25','Q75'});

fprintf('\n===== F02：TV类双声结构 =====\n');
disp(F02Summary);

%% 5. 可视化：共同声学特征箱线图
for i = 1:numel(features)
    fig = figure('Name',['Boxplot_' features{i}]);
    boxplot(T.(features{i}),Y);
    title([features{i} ' by Call Type']);
    xlabel('Call Type'); ylabel(features{i}); grid on;
    saveas(fig,fullfile(pwd,[ 'Q1_' features{i} '_boxplot.png']));
end

% PulseRate：仅比较mod与tv
pulseUse = (Yraw=="mod" | Yraw=="tv") & isfinite(Traw.PulseRate);
fig = figure('Name','PulseRate_mod_tv');
boxplot(Traw.PulseRate(pulseUse),Yraw(pulseUse));
title('PulseRate: mod vs tv');
xlabel('Call Type'); ylabel('PulseRate'); grid on;
saveas(fig,fullfile(pwd,'Q1_PulseRate_boxplot.png'));

% F02：仅TV
fig = figure('Name','F02_tv');
histogram(f02(idxTV));
title('F02 Distribution in TV Calls');
xlabel('F02'); ylabel('Frequency'); grid on;
saveas(fig,fullfile(pwd,'Q1_F02_tv_histogram.png'));

%% 6. Kruskal-Wallis + Dunn-Holm
KW = table();
Dunn = table();

% 共同特征：三类比较
for i = 1:numel(features)
    fname = features{i};
    x = T.(fname);

    [p,tbl] = kruskalwallis(x,Y,'off');
    H = tbl{2,5};
    n = numel(x);
    k = numel(classes);
    eps2 = max(0,(H-k+1)/(n-k));

    row = table(string(fname),n,H,p,eps2, ...
        'VariableNames',{'Feature','N','H','PValue','EpsilonSquared'});
    KW = [KW;row]; %#ok<AGROW>

    D = dunnHolm(x,Y,classes);
    D.Feature = repmat(string(fname),height(D),1);
    Dunn = [Dunn;D]; %#ok<AGROW>
end

% PulseRate：只比较mod与tv，不把flat的缺失当作0
x = Traw.PulseRate(pulseUse);
yp = Yraw(pulseUse);
pulseClasses = ["mod","tv"];
[p,tbl] = kruskalwallis(x,yp,'off');
H = tbl{2,5};
n = numel(x); k = 2;
eps2 = max(0,(H-k+1)/(n-k));
KW = [KW; table("PulseRate_mod_vs_tv",n,H,p,eps2, ...
    'VariableNames',{'Feature','N','H','PValue','EpsilonSquared'})]; %#ok<AGROW>

D = dunnHolm(x,yp,pulseClasses);
D.Feature = repmat("PulseRate_mod_vs_tv",height(D),1);
Dunn = [Dunn;D];

KW = sortrows(KW,'EpsilonSquared','descend');

fprintf('\n===== Kruskal-Wallis检验及效应量排序 =====\n');
disp(KW);
fprintf('\n===== Dunn-Holm两两比较 =====\n');
disp(Dunn);

%% 7. PERMANOVA：共同特征的整体差异
% 先对共同特征标准化，再使用欧氏距离平方和构造伪F统计量。
% 置换在同一采样日期内进行，控制日期分组。
Z = zscore(X);
dateGroup = string(T.Date);
[Fperm,pPerm] = permanovaWithinDate(Z,Y,dateGroup,4999);

fprintf('\n===== PERMANOVA =====\n');
fprintf('Pseudo-F = %.4f\n',Fperm);
fprintf('Permutation p = %.6f\n',pPerm);

%% 8. 三分类模型：五折交叉验证逻辑回归
Ycat = categorical(Y,classes);
cv = cvpartition(Ycat,'KFold',5);
pred = strings(numel(Y),1);

for fold = 1:cv.NumTestSets
    tr = training(cv,fold);
    te = test(cv,fold);

    % 标准化参数只由训练集计算，避免数据泄漏
    mu = mean(X(tr,:),1);
    sd = std(X(tr,:),0,1);
    sd(sd==0) = 1;

    Xtr = (X(tr,:)-mu)./sd;
    Xte = (X(te,:)-mu)./sd;

    learner = templateLinear('Learner','logistic');
    model = fitcecoc(Xtr,Ycat(tr),'Learners',learner);
    pred(te) = string(predict(model,Xte));
end

predCat = categorical(pred,classes);
[C,~] = confusionmat(Ycat,predCat,'Order',categorical(classes));

tp = diag(C);
recall = tp ./ max(sum(C,2),1);
precision = tp ./ max(sum(C,1)',1);
f1 = 2*precision.*recall ./ max(precision+recall,eps);
accuracy = sum(tp)/sum(C(:));
macroF1 = mean(f1);

fprintf('\n===== 三分类交叉验证结果 =====\n');
disp(array2table(C,'VariableNames',cellstr(classes), ...
    'RowNames',cellstr(classes)));
fprintf('Accuracy = %.4f\n',accuracy);
fprintf('Macro-F1 = %.4f\n',macroF1);

fig = figure('Name','ThreeClass_Confusion');
confusionchart(C,cellstr(classes));
title('Three-Class Classification (5-fold CV)');
saveas(fig,'Q1_ThreeClass_Confusion.png');

ClassificationMetrics = table(accuracy,macroF1, ...
    'VariableNames',{'Accuracy','MacroF1'});

%% 9. flat与mod二分类（不包含TV）
idxFM = (Y=="flat" | Y=="mod");
Xfm = X(idxFM,:);
Yfm = categorical(Y(idxFM),["flat","mod"]);
cv2 = cvpartition(Yfm,'KFold',5);
predFM = strings(numel(Yfm),1);

for fold = 1:cv2.NumTestSets
    tr = training(cv2,fold);
    te = test(cv2,fold);

    mu = mean(Xfm(tr,:),1);
    sd = std(Xfm(tr,:),0,1);
    sd(sd==0) = 1;

    model = fitclinear((Xfm(tr,:)-mu)./sd,Yfm(tr), ...
        'Learner','logistic');
    predFM(te) = string(predict(model,(Xfm(te,:)-mu)./sd));
end

predFMCat = categorical(predFM,["flat","mod"]);
[CFM,~] = confusionmat(Yfm,predFMCat, ...
    'Order',categorical(["flat","mod"]));

fprintf('\n===== flat/mod二分类结果 =====\n');
disp(CFM);

fig = figure('Name','FlatMod_Confusion');
confusionchart(CFM,{'flat','mod'});
title('Flat vs Mod (5-fold CV)');
saveas(fig,'Q1_FlatMod_Confusion.png');

%% 10. 输出结果
outDir = fullfile(pwd,'Q1_Results');
if ~exist(outDir,'dir')
    mkdir(outDir);
end

writetable(Result,fullfile(outDir,'Descriptive_Statistics.xlsx'));
writetable(F02Summary,fullfile(outDir,'F02_TV_Summary.xlsx'));
writetable(KW,fullfile(outDir,'Kruskal_Wallis.xlsx'));
writetable(Dunn,fullfile(outDir,'Dunn_Holm.xlsx'));
writetable(ClassificationMetrics,fullfile(outDir,'Classification_Metrics.xlsx'));

PERMANOVA_Result = table(Fperm,pPerm, ...
    'VariableNames',{'PseudoF','PermutationP'});
writetable(PERMANOVA_Result,fullfile(outDir,'PERMANOVA.xlsx'));

fprintf('\n第一问分析脚本运行结束。结果已保存至：%s\n',outDir);

%% ======================== 局部函数 ========================

function D = dunnHolm(x,y,classes)
% Dunn秩和两两比较，采用Holm方法校正多重检验
    x = x(:); y = string(y(:));
    n = numel(x);
    r = tiedrank(x);

    [~,~,ic] = unique(x);
    tieCounts = accumarray(ic,1);
    V = n*(n+1)/12 - sum(tieCounts.^3-tieCounts)/(12*(n-1));

    pairs = nchoosek(1:numel(classes),2);
    m = size(pairs,1);
    A = strings(m,1); B = strings(m,1);
    Z = zeros(m,1); P = zeros(m,1);

    for q = 1:m
        ia = y==classes(pairs(q,1));
        ib = y==classes(pairs(q,2));
        na = sum(ia); nb = sum(ib);

        z = (mean(r(ia))-mean(r(ib))) / sqrt(V*(1/na+1/nb));
        Z(q) = z;
        P(q) = erfc(abs(z)/sqrt(2));
        A(q) = classes(pairs(q,1));
        B(q) = classes(pairs(q,2));
    end

    [ps,ord] = sort(P);
    adjSorted = zeros(m,1);
    running = 0;
    for q = 1:m
        running = max(running,min(1,(m-q+1)*ps(q)));
        adjSorted(q) = running;
    end
    adj = zeros(m,1);
    adj(ord) = adjSorted;

    D = table(A,B,Z,P,adj, ...
        'VariableNames',{'Group1','Group2','Z','PValue','HolmP'});
end

function [Fobs,p] = permanovaWithinDate(X,Y,dateGroup,B)
% 单因素PERMANOVA伪F；标签仅在同一日期内部置换
    Y = string(Y(:));
    dateGroup = string(dateGroup(:));
    classes = unique(Y);
    n = size(X,1);
    k = numel(classes);

    grand = mean(X,1);
    SST = sum(sum((X-grand).^2));
    SSW = withinSS(X,Y,classes);
    SSB = SST-SSW;
    Fobs = (SSB/(k-1))/(SSW/(n-k));

    exceed = 0;
    dates = unique(dateGroup);

    for b = 1:B
        Yperm = Y;
        for j = 1:numel(dates)
            idx = find(dateGroup==dates(j));
            if numel(idx)>1
                Yperm(idx) = Yperm(idx(randperm(numel(idx))));
            end
        end

        SSWperm = withinSS(X,Yperm,classes);
        SSBperm = SST-SSWperm;
        Fperm = (SSBperm/(k-1))/(SSWperm/(n-k));
        exceed = exceed + (Fperm >= Fobs);
    end

    p = (exceed+1)/(B+1);
end

function SSW = withinSS(X,Y,classes)
    SSW = 0;
    for j = 1:numel(classes)
        idx = Y==classes(j);
        if any(idx)
            center = mean(X(idx,:),1);
            SSW = SSW + sum(sum((X(idx,:)-center).^2));
        end
    end
end
