
clc;
clear;
close all;


%% =========================================================
% 1. 路径及参数设置
%% =========================================================

root_folder = ...
    'E:\A我的孩子们\1.水下图像增强\补充材料\随机种子结果';

% 五组随机种子
seeds = {'4', '42', '123', '2024', '3407'};

% 需要评价的文件夹
dataset_name = 'c-60';

% 评价指标
metric_names = {'UCIQE', 'UIQM', 'UICM', 'UISM'};

% 随机种子数量
num_seeds = length(seeds);

% 每组预期图像数量
expected_images = 60;

% 是否只读取带有_fake后缀的图像
ONLY_FAKE = true;

% Excel保存路径
save_file = fullfile(root_folder, ...
    '五组随机种子_c-60_无参考指标结果.xlsx');


%% =========================================================
% 2. 初始化结果
%% =========================================================

% 每张图像的详细评价结果
All_Results = cell(0, 7);

% 各组独立统计
Independent_Results = cell(0, 6);

% 异常记录
Error_Results = cell(0, 3);

% 保存每组结果
Seed_Tables = cell(num_seeds, 1);

% 支持的图像格式
valid_extensions = {
    '.jpg', '.jpeg', '.png', ...
    '.bmp', '.tif', '.tiff'
    };


%% =========================================================
% 3. 遍历五组随机种子
%% =========================================================

for m = 1:num_seeds

    seed_name = seeds{m};

    dataset_path = fullfile( ...
        root_folder, seed_name, dataset_name);

    fprintf('\n========================================\n');
    fprintf('随机种子: %s\n', seed_name);
    fprintf('图像路径: %s\n', dataset_path);
    fprintf('========================================\n');


    %% 检查文件夹

    if ~isfolder(dataset_path)

        fprintf('文件夹不存在，跳过！\n');

        Error_Results(end+1,:) = {
            seed_name, ...
            '', ...
            '文件夹不存在'
            };

        Seed_Tables{m} = cell2table( ...
            cell(0,6), ...
            'VariableNames', ...
            {'Image','Fake_Image', ...
             'UCIQE','UIQM','UICM','UISM'});

        Independent_Results(end+1,:) = {
            seed_name, 0, NaN, NaN, NaN, NaN
            };

        continue;

    end


    %% =====================================================
    % 4. 搜索所有图像
    %% =====================================================

    all_files = dir(dataset_path);

    all_files = all_files(~[all_files.isdir]);

    valid_mask = false(length(all_files), 1);

    for k = 1:length(all_files)

        [~, file_stem, ext] = ...
            fileparts(all_files(k).name);

        % 判断是否为图像文件
        is_image = ismember( ...
            lower(ext), valid_extensions);

        if ONLY_FAKE

            % 只读取网络生成的fake图像
            is_fake = endsWith( ...
                lower(file_stem), '_fake');

            valid_mask(k) = is_image && is_fake;

        else

            valid_mask(k) = is_image;

        end

    end

    img_files = all_files(valid_mask);

    num_images = length(img_files);

    fprintf('检测到生成图像数量: %d\n', num_images);

    if num_images ~= expected_images

        fprintf('警告: 当前图像数量不是预期的%d张！\n', ...
            expected_images);

    end


    %% 初始化当前组的结果

    Current_Results = cell(0, 6);

    matched_names = {};


    %% =====================================================
    % 5. 逐张评价图像
    %% =====================================================

    for i = 1:num_images

        img_name = img_files(i).name;

        img_path = fullfile(dataset_path, img_name);

        fprintf('[%d/%d] %s\n', ...
            i, num_images, img_name);

        try

            %% 读取图像

            img = imread(img_path);

            % 删除多余通道
            if size(img,3) > 3
                img = img(:,:,1:3);
            end

            % 灰度图像转换为RGB
            if size(img,3) == 1
                img = repmat(img, [1,1,3]);
            end


            %% 统一图像名称

            [~, image_stem, ~] = fileparts(img_name);

            % 4_img__fake.png -> 4_img_
            if endsWith(lower(image_stem), '_fake')

                image_stem = ...
                    image_stem(1:end-length('_fake'));

            end

            % 统一文件名大小写，便于跨种子匹配
            image_key = lower(image_stem);


            %% 防止同一张图像被重复评价

            if ismember(image_key, matched_names)

                Error_Results(end+1,:) = {
                    seed_name, ...
                    img_name, ...
                    '重复图像名称'
                    };

                continue;

            end


            %% ==========================
            % UCIQE
            %% ==========================

            uciqe_value = UCIQE(img);


            %% ==========================
            % UIQM
            %% ==========================

            uiqm_value = UIQM(img);


            %% ==========================
            % UICM
            %% ==========================

            [~,~,~,~,uicm_value] = UICM(img);


            %% ==========================
            % UISM
            %% ==========================

            uism_value = UISM(img);


            %% 检查指标有效性

            metric_values = [
                uciqe_value, ...
                uiqm_value, ...
                uicm_value, ...
                uism_value
                ];

            if any(isnan(metric_values)) || ...
               any(isinf(metric_values))

                Error_Results(end+1,:) = {
                    seed_name, ...
                    img_name, ...
                    '存在NaN或Inf指标'
                    };

                continue;

            end


            %% 保存当前组逐图像结果

            Current_Results(end+1,:) = {

                image_key, ...
                img_name, ...
                uciqe_value, ...
                uiqm_value, ...
                uicm_value, ...
                uism_value

                };


            %% 保存全部逐图像结果

            All_Results(end+1,:) = {

                seed_name, ...
                image_key, ...
                img_name, ...
                uciqe_value, ...
                uiqm_value, ...
                uicm_value, ...
                uism_value

                };

            matched_names{end+1} = image_key;


        catch ME

            fprintf('评价失败: %s\n', ME.message);

            Error_Results(end+1,:) = {

                seed_name, ...
                img_name, ...
                ME.message

                };

        end

    end


    %% =====================================================
    % 6. 当前随机种子的独立平均性能
    %% =====================================================

    T_seed = cell2table(Current_Results, ...
        'VariableNames', ...
        {'Image', ...
         'Fake_Image', ...
         'UCIQE', ...
         'UIQM', ...
         'UICM', ...
         'UISM'});

    Seed_Tables{m} = T_seed;

    valid_count = height(T_seed);

    if valid_count > 0

        avg_uciqe = mean(T_seed.UCIQE);

        avg_uiqm = mean(T_seed.UIQM);

        avg_uicm = mean(T_seed.UICM);

        avg_uism = mean(T_seed.UISM);

    else

        avg_uciqe = NaN;
        avg_uiqm = NaN;
        avg_uicm = NaN;
        avg_uism = NaN;

    end


    fprintf('\n----------------------------------------\n');
    fprintf('Seed %s 评价完成\n', seed_name);
    fprintf('成功评价: %d 张\n', valid_count);

    fprintf('UCIQE = %.6f\n', avg_uciqe);
    fprintf('UIQM  = %.6f\n', avg_uiqm);
    fprintf('UICM  = %.6f\n', avg_uicm);
    fprintf('UISM  = %.6f\n', avg_uism);


    Independent_Results(end+1,:) = {

        seed_name, ...
        valid_count, ...
        avg_uciqe, ...
        avg_uiqm, ...
        avg_uicm, ...
        avg_uism

        };

end


%% =========================================================
% 7. 确定五组共有的有效图像
%% =========================================================

common_images = Seed_Tables{1}.Image;

for m = 2:num_seeds

    common_images = intersect( ...
        common_images, ...
        Seed_Tables{m}.Image, ...
        'stable');

end

num_common_images = length(common_images);

fprintf('\n========================================\n');
fprintf('五组共有有效图像数量: %d\n', ...
    num_common_images);
fprintf('========================================\n');

if num_common_images ~= expected_images

    fprintf(['警告: 共同有效图像数量不等于%d，' ...
        '请检查异常记录！\n'], expected_images);

end


%% =========================================================
% 8. 创建全部图像明细表
%% =========================================================

T_All = cell2table(All_Results, ...
    'VariableNames', ...
    {'Seed', ...
     'Image', ...
     'Fake_Image', ...
     'UCIQE', ...
     'UIQM', ...
     'UICM', ...
     'UISM'});


%% 各组独立统计表

T_Independent = cell2table( ...
    Independent_Results, ...
    'VariableNames', ...
    {'Seed', ...
     'Image_Count', ...
     'UCIQE', ...
     'UIQM', ...
     'UICM', ...
     'UISM'});


%% =========================================================
% 9. 基于共同有效图像计算各组平均指标
%% =========================================================

% 行：五组随机种子
% 列：四个评价指标

Mean_Matrix = NaN(num_seeds, 4);

Summary_Results = cell(num_seeds, 6);

for m = 1:num_seeds

    T_seed = Seed_Tables{m};

    mask = ismember( ...
        T_seed.Image, common_images);

    T_valid = T_seed(mask,:);

    if height(T_valid) > 0

        Mean_Matrix(m,1) = mean(T_valid.UCIQE);

        Mean_Matrix(m,2) = mean(T_valid.UIQM);

        Mean_Matrix(m,3) = mean(T_valid.UICM);

        Mean_Matrix(m,4) = mean(T_valid.UISM);

    end

    Summary_Results(m,:) = {

        seeds{m}, ...
        height(T_valid), ...
        Mean_Matrix(m,1), ...
        Mean_Matrix(m,2), ...
        Mean_Matrix(m,3), ...
        Mean_Matrix(m,4)

        };

end

T_Summary = cell2table(Summary_Results, ...
    'VariableNames', ...
    {'Seed', ...
     'Image_Count', ...
     'UCIQE', ...
     'UIQM', ...
     'UICM', ...
     'UISM'});


%% =========================================================
% 10. 计算五组随机种子的整体稳定性
%% =========================================================

Stability_Results = cell(4, 11);

for k = 1:4

    values = Mean_Matrix(:,k);

    valid_count = sum(isfinite(values));

    if valid_count == num_seeds && ...
            num_common_images > 0

        % 五组平均性能的均值
        mean_value = mean(values);

        % 样本方差：分母N-1
        variance_value = var(values, 0);

        % 样本标准差：分母N-1
        std_value = std(values, 0);

        % 总体方差：分母N
        population_variance = var(values, 1);

        % 总体标准差：分母N
        population_std = std(values, 1);

        min_value = min(values);

        max_value = max(values);

        range_value = max_value - min_value;

    else

        mean_value = NaN;
        variance_value = NaN;
        std_value = NaN;
        population_variance = NaN;
        population_std = NaN;
        min_value = NaN;
        max_value = NaN;
        range_value = NaN;

    end

    Stability_Results(k,:) = {

        metric_names{k}, ...
        valid_count, ...
        num_common_images, ...
        mean_value, ...
        variance_value, ...
        std_value, ...
        population_variance, ...
        population_std, ...
        min_value, ...
        max_value, ...
        range_value

        };

end

T_Stability = cell2table( ...
    Stability_Results, ...
    'VariableNames', ...
    {'Metric', ...
     'Seed_Count', ...
     'Image_Count', ...
     'Mean', ...
     'Variance', ...
     'Std', ...
     'Population_Variance', ...
     'Population_Std', ...
     'Min', ...
     'Max', ...
     'Range'});


%% =========================================================
% 11. 获取所有实验组的图像名称
%% =========================================================

all_image_names = {};

for m = 1:num_seeds

    all_image_names = union( ...
        all_image_names, ...
        Seed_Tables{m}.Image, ...
        'stable');

end

num_all_images = length(all_image_names);


%% =========================================================
% 12. 计算每张图像在五组随机种子中的稳定性
%% =========================================================

Comparison_Tables = cell(4,1);

Image_Stability_Results = cell(4,8);

for k = 1:4

    metric_name = metric_names{k};

    % 每行一张图像
    % 每列一个随机种子

    Metric_Matrix = NaN( ...
        num_all_images, num_seeds);


    %% 根据图像名称匹配各组评价结果

    for m = 1:num_seeds

        T_seed = Seed_Tables{m};

        [is_matched, location] = ismember( ...
            all_image_names, T_seed.Image);

        metric_values = T_seed.(metric_name);

        Metric_Matrix(is_matched,m) = ...
            metric_values(location(is_matched));

    end


    %% 逐图像统计

    image_mean = NaN(num_all_images,1);

    image_variance = NaN(num_all_images,1);

    image_std = NaN(num_all_images,1);

    image_population_variance = NaN(num_all_images,1);

    image_population_std = NaN(num_all_images,1);

    image_min = NaN(num_all_images,1);

    image_max = NaN(num_all_images,1);

    image_range = NaN(num_all_images,1);

    image_count = sum(isfinite(Metric_Matrix),2);


    for i = 1:num_all_images

        values = Metric_Matrix(i,:);

        % 只有五组数据全部有效才统计
        if all(isfinite(values))

            image_mean(i) = mean(values);

            image_variance(i) = var(values,0);

            image_std(i) = std(values,0);

            image_population_variance(i) = ...
                var(values,1);

            image_population_std(i) = ...
                std(values,1);

            image_min(i) = min(values);

            image_max(i) = max(values);

            image_range(i) = ...
                image_max(i) - image_min(i);

        end

    end


    %% 创建逐图像对比表

    T_Comparison = table( ...
        all_image_names(:), ...
        'VariableNames', {'Image'});


    % MATLAB变量名不能直接使用数字开头
    % 因此采用Seed_4、Seed_42等命名

    for m = 1:num_seeds

        column_name = ['Seed_', seeds{m}];

        T_Comparison.(column_name) = ...
            Metric_Matrix(:,m);

    end

    T_Comparison.Count = image_count;

    T_Comparison.Mean = image_mean;

    T_Comparison.Variance = image_variance;

    T_Comparison.Std = image_std;

    T_Comparison.Population_Variance = ...
        image_population_variance;

    T_Comparison.Population_Std = ...
        image_population_std;

    T_Comparison.Min = image_min;

    T_Comparison.Max = image_max;

    T_Comparison.Range = image_range;

    Comparison_Tables{k} = T_Comparison;


    %% =====================================================
    % 13. 汇总逐图像标准差
    %% =====================================================

    valid_mask = image_count == num_seeds;

    valid_std = image_std(valid_mask);

    valid_variance = image_variance(valid_mask);

    if ~isempty(valid_std)

        mean_image_std = mean(valid_std);

        mean_image_variance = mean(valid_variance);

        rms_image_std = sqrt(mean_image_variance);

        min_image_std = min(valid_std);

        max_image_std = max(valid_std);

        median_image_std = median(valid_std);

    else

        mean_image_std = NaN;
        mean_image_variance = NaN;
        rms_image_std = NaN;
        min_image_std = NaN;
        max_image_std = NaN;
        median_image_std = NaN;

    end

    Image_Stability_Results(k,:) = {

        metric_name, ...
        sum(valid_mask), ...
        mean_image_std, ...
        mean_image_variance, ...
        rms_image_std, ...
        min_image_std, ...
        max_image_std, ...
        median_image_std

        };

end


T_Image_Stability = cell2table( ...
    Image_Stability_Results, ...
    'VariableNames', ...
    {'Metric', ...
     'Image_Count', ...
     'Mean_Image_Std', ...
     'Mean_Image_Variance', ...
     'RMS_Image_Std', ...
     'Min_Image_Std', ...
     'Max_Image_Std', ...
     'Median_Image_Std'});


%% =========================================================
% 14. 生成论文使用的Mean ± Std格式
%% =========================================================

Paper_Results = cell(1,8);

Paper_Results{1} = 'Ours';

Paper_Results{2} = dataset_name;

Paper_Results{3} = num_seeds;

Paper_Results{4} = num_common_images;

for k = 1:4

    mean_value = T_Stability.Mean(k);

    std_value = T_Stability.Std(k);

    if isfinite(mean_value) && isfinite(std_value)

        Paper_Results{4+k} = sprintf( ...
            '%.4f %s %.4f', ...
            mean_value, char(177), std_value);

    else

        Paper_Results{4+k} = 'N/A';

    end

end

T_Paper = cell2table(Paper_Results, ...
    'VariableNames', ...
    {'Method', ...
     'Dataset', ...
     'Seeds', ...
     'Images', ...
     'UCIQE', ...
     'UIQM', ...
     'UICM', ...
     'UISM'});


%% =========================================================
% 15. 生成异常记录
%% =========================================================

T_Error = cell2table(Error_Results, ...
    'VariableNames', ...
    {'Seed', ...
     'Image', ...
     'Error'});


%% =========================================================
% 16. 评价参数记录
%% =========================================================

Config_Results = {

    'Root_Folder', root_folder;

    'Dataset', dataset_name;

    'Seeds', strjoin(seeds, ', ');

    'Seed_Count', num_seeds;

    'Expected_Images', expected_images;

    'Common_Images', num_common_images;

    'Success_Evaluations', height(T_All);

    'Only_Fake', ONLY_FAKE;

    'Resize', 'No';

    'Sample_Std', 'N-1';

    'Population_Std', 'N'

    };

T_Config = cell2table(Config_Results, ...
    'VariableNames', {'Parameter','Value'});


%% =========================================================
% 17. 保存Excel
%% =========================================================

% 删除之前生成的同名Excel
% 防止旧工作表残留

if isfile(save_file)
    delete(save_file);
end


%% 论文结果

writetable(T_Paper, save_file, ...
    'Sheet', '论文结果');


%% 五组实验平均性能

writetable(T_Summary, save_file, ...
    'Sheet', '总体统计');


%% 五组随机种子的整体稳定性

writetable(T_Stability, save_file, ...
    'Sheet', '随机种子稳定性');


%% 各组独立统计

writetable(T_Independent, save_file, ...
    'Sheet', '各组独立统计');


%% 逐图像稳定性汇总

writetable(T_Image_Stability, save_file, ...
    'Sheet', '逐图像稳定性汇总');


%% 四个指标的逐图像对比

for k = 1:4

    sheet_name = [metric_names{k}, '对比'];

    writetable( ...
        Comparison_Tables{k}, ...
        save_file, ...
        'Sheet', sheet_name);

end


%% 全部图像评价明细

writetable(T_All, save_file, ...
    'Sheet', '全部图像结果');


%% 分别保存五组实验结果

for m = 1:num_seeds

    writetable( ...
        Seed_Tables{m}, ...
        save_file, ...
        'Sheet', seeds{m});

end


%% 异常记录

writetable(T_Error, save_file, ...
    'Sheet', '异常记录');


%% 评价参数

writetable(T_Config, save_file, ...
    'Sheet', '评价参数');


%% =========================================================
% 18. 控制台输出结果
%% =========================================================

fprintf('\n========================================\n');
fprintf('五组实验平均性能：\n');
fprintf('========================================\n');

disp(T_Summary);


fprintf('\n========================================\n');
fprintf('五组随机种子的整体稳定性：\n');
fprintf('========================================\n');

disp(T_Stability);


fprintf('\n========================================\n');
fprintf('逐图像稳定性汇总：\n');
fprintf('========================================\n');

disp(T_Image_Stability);


fprintf('\n========================================\n');
fprintf('论文结果 Mean ± Std：\n');
fprintf('========================================\n');

disp(T_Paper);


%% 直接输出LaTeX格式

fprintf('\nLaTeX格式：\n');

for k = 1:4

    fprintf('%s: ', metric_names{k});

    if isfinite(T_Stability.Mean(k)) && ...
            isfinite(T_Stability.Std(k))

        fprintf('$%.4f \\pm %.4f$\n', ...
            T_Stability.Mean(k), ...
            T_Stability.Std(k));

    else

        fprintf('N/A\n');

    end

end


%% 最终完整性检查

fprintf('\n========================================\n');
fprintf('全部评价完成！\n');
fprintf('========================================\n');

fprintf('随机种子数量: %d\n', num_seeds);

fprintf('每组预期图像数量: %d\n', expected_images);

fprintf('成功评价总数量: %d\n', height(T_All));

fprintf('五组共有有效图像: %d\n', ...
    num_common_images);

fprintf('异常记录数量: %d\n', height(T_Error));

if height(T_All) == num_seeds * expected_images ...
        && num_common_images == expected_images

    fprintf('评价完整：5组 × 60张 = 300张！\n');

else

    fprintf('警告：评价结果不完整，请检查异常记录。\n');

end

fprintf('\n结果保存路径：\n%s\n', save_file);

fprintf('========================================\n');
