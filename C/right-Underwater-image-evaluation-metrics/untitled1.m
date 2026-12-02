%% 不同鱼种识别与检测方法混淆矩阵对比
% 5个混淆矩阵横向单排
% 中英文对照标签，均为单行
% 所有文字统一使用黑色
% 每个混淆矩阵采用独立颜色范围
% 增加底部空间，避免横坐标标题与(a)-(e)重叠

clear;
clc;
close all;

%% 1 类别名称（中英文对照，单行显示）
classNames = { ...
    '鲫鱼 Crucian carp', ...
    '鲈鱼 Perch', ...
    '花鲢 Bighead carp', ...
    '草鱼 Grass carp' ...
};

%% 2 混淆矩阵数据
% 行：真实类别
% 列：预测类别
% 类别顺序：[鲫鱼 鲈鱼 花鲢 草鱼]

% YOLOv5
CM1 = [
    438  31   8  23;
     35 426  11  28;
     10   8 421  61;
     15  19  54 412
];

% YOLOv5 + ResNet50
CM2 = [
    385  62  18  35;
     66 371  20  43;
     19  15 368  98;
     28  24  92 356
];

% YOLOv5 + EfficientNet
CM3 = [
    397  55  14  34;
     53 389  18  40;
     16  13 382  89;
     25  20  81 374
];

% YOLOv5 + WS-DAN
CM4 = [
    421  42  11  26;
     43 415  13  29;
     11  10 407  72;
     18  15  67 400
];

% Ours
CM5 = [
    467  20   4   9;
     22 461   5  12;
      4   3 468  25;
      7   6  24 463
];

CM_all = {CM1, CM2, CM3, CM4, CM5};

%% 3 蓝白渐变色图
nColor = 256;

c1 = [1.00 1.00 1.00];   % 白色
c2 = [0.70 0.84 0.95];   % 浅蓝
c3 = [0.03 0.25 0.52];   % 深蓝

n1 = round(nColor/2);
n2 = nColor - n1;

map1 = [
    linspace(c1(1), c2(1), n1)', ...
    linspace(c1(2), c2(2), n1)', ...
    linspace(c1(3), c2(3), n1)'
];

map2 = [
    linspace(c2(1), c3(1), n2)', ...
    linspace(c2(2), c3(2), n2)', ...
    linspace(c2(3), c3(3), n2)'
];

blueMap = [map1; map2];

%% 4 创建图窗
figure( ...
    'Color', 'w', ...
    'Position', [30 100 1950 600]);

t = tiledlayout(1, 5, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

%% 5 绘制5个混淆矩阵
for k = 1:5

    ax = nexttile;

    CM = CM_all{k};

    % 当前混淆矩阵独立最大值
    localMax = max(CM(:));

    %% 绘制混淆矩阵
    imagesc(ax, CM);

    axis(ax, 'square');

    % 每个子图独立颜色范围
    clim(ax, [0 localMax]);

    % 蓝白渐变
    colormap(ax, blueMap);

    %% 坐标刻度
    xticks(ax, 1:4);
    yticks(ax, 1:4);

    xticklabels(ax, classNames);
    yticklabels(ax, classNames);

    % 横坐标标签旋转30°，避免中英文标签重叠
    xtickangle(ax, 30);

    %% 横坐标标题
    xlabel(ax, ...
        '预测类别 Predicted class', ...
        'FontName', 'SimSun', ...
        'FontSize', 10, ...
        'FontWeight', 'normal', ...
        'Color', 'k');

    %% 纵坐标标题
    ylabel(ax, ...
        '真实类别 True class', ...
        'FontName', 'SimSun', ...
        'FontSize', 10, ...
        'FontWeight', 'normal', ...
        'Color', 'k');

    %% 写入混淆矩阵数值
    % 所有数值统一使用黑色
    for i = 1:4
        for j = 1:4

            value = CM(i,j);

            text(ax, ...
                j, ...
                i, ...
                sprintf('%d', value), ...
                'HorizontalAlignment', 'center', ...
                'VerticalAlignment', 'middle', ...
                'FontName', 'Times New Roman', ...
                'FontSize', 10, ...
                'FontWeight', 'normal', ...
                'Color', 'k');

        end
    end

    %% 子图标签
    switch k

        case 1
            subLabel = '(a) YOLOv5';

        case 2
            subLabel = '(b) YOLOv5+ResNet50';

        case 3
            subLabel = '(c) YOLOv5+EfficientNet';

        case 4
            subLabel = '(d) YOLOv5+WS-DAN';

        case 5
            subLabel = '(e) 本文方法 Ours';

    end

    %% 子图标签放置在底部
    % 下移，避免与"预测类别 Predicted class"重叠
    text(ax, ...
        0.5, -0.48, ...
        subLabel, ...
        'Units', 'normalized', ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'top', ...
        'FontName', 'Times New Roman', ...
        'FontSize', 11, ...
        'FontWeight', 'bold', ...
        'Color', 'k');

    %% 坐标轴整体样式
    set(ax, ...
        'FontName', 'SimSun', ...
        'FontSize', 8.5, ...
        'LineWidth', 1, ...
        'TickLength', [0 0], ...
        'YDir', 'reverse', ...
        'TickLabelInterpreter', 'none', ...
        'XColor', 'k', ...
        'YColor', 'k', ...
        'Box', 'on');

end

%% 6 调整整体布局
% 增大底部空间
% 排列顺序：
% 鱼种标签
% ↓
% 预测类别 Predicted class
% ↓
% (a)-(e) 子图标签

t.OuterPosition = [0.02 0.28 0.97 0.67];

%% 7 保存600 dpi图片
exportgraphics(gcf, ...
    'Fig8_confusion_matrix_comparison.tif', ...
    'Resolution', 600);

exportgraphics(gcf, ...
    'Fig8_confusion_matrix_comparison.png', ...
    'Resolution', 600);