%% -------------------------------------------------------------------- %%
%            FINAL CROP MONITORING & PREDICTION SYSTEM                %
%----------------------------------------------------------------------%%
% This script is the final version for the AI-powered crop monitoring
% system, enhanced to integrate hyperspectral and ground sensor data.
%
% Workflow:
% 1.  Loads hyperspectral, ground truth, and sensor data from local files.
% 2.  Trains an optimized Support Vector Machine (SVM) model with fused features.
% 3.  Generates a prediction map image ('prediction_maps.png').
% 4.  Analyzes environmental data to predict future risks ('predictions.txt').
%
% Version: 7.0 (Data Fusion)
% Date: 19-Sep-2025
%% -------------------------------------------------------------------- %%


clear; clc; close all;


%% =================== CONFIGURATION ===================
dataset_name = 'IndianPines';
num_folds = 10; % Using 10 folds for robust validation


%% =================== STEP 1: TRAIN MODEL & GENERATE RESULTS ===================
fprintf('--- STEP 1: MODEL TRAINING & ANALYSIS ---\n');


% --- Data Loading & Preprocessing ---
% *** USER ACTION REQUIRED: SET YOUR FILE PATHS HERE ***
hyperspectral_file = fullfile('data', 'Indian_pines_corrected.mat');
ground_truth_file = fullfile('data', 'Indian_pines_gt.mat');
sensor_data_file = fullfile('data', 'sensor_data.csv');

[hypercube, gt, class_names, sensor_data] = loadData(hyperspectral_file, ground_truth_file, sensor_data_file);
fprintf('Datasets loaded successfully.\n');
[cube_processed, ~] = preprocessData(hypercube);
fprintf('Preprocessing complete.\n');


% --- Feature Engineering (with Sensor Data Fusion) ---
features = extractAllFeatures(cube_processed, gt, sensor_data);


% --- Model Validation (K-Fold) ---
fprintf('\n--- Starting %d-Fold Cross-Validation ---\n', num_folds);
[mean_accuracy, std_accuracy] = evaluateModelWithKFold(features, num_folds);
fprintf('\n--- K-Fold Cross-Validation Summary ---\n');
fprintf('Model Performance: %.2f%% (+/- %.2f%%)\n', mean_accuracy * 100, std_accuracy * 100);


% --- Final Model Training ---
fprintf('\n--- Training Final Optimized Model on 100%% of Labeled Data ---\n');
final_model = trainFinalModel(features);


% --- Visualization & Saving of Training Results ---
[prediction_map, ~] = evaluate_and_display_results(cube_processed, gt, final_model, features, class_names);
fprintf('--- MODEL TRAINING AND INITIAL PREDICTION COMPLETE ---\n');




%% =================== STEP 2: PREDICT FUTURE CONDITIONS ===================
fprintf('\n--- STEP 2: PREDICTING FUTURE CONDITIONS ---\n');


% --- Predict Future Risks & Save for UI ---
predictFutureConditions(prediction_map, sensor_data, class_names);


fprintf('\n--- SCRIPT COMPLETE ---\n');
fprintf('All output files have been generated in the ''output'' directory.\n');
fprintf('You can now view the results by opening the ''crop_monitoring_dashboard.html'' file.\n');


%% -------------------------------------------------------------------- %%
%                         LOCAL FUNCTIONS                               %
%----------------------------------------------------------------------%%


%% DATA MANAGEMENT
function [hypercube, gt, class_names, sensor_data] = loadData(hyperspectral_file, ground_truth_file, sensor_data_file)
    % Load Hyperspectral and Ground Truth Data
    if ~exist(hyperspectral_file, 'file') || ~exist(ground_truth_file, 'file')
        error('Hyperspectral or Ground Truth data files not found. Please place them in the specified path.');
    end
    
    data = load(hyperspectral_file);
    gt_data = load(ground_truth_file);
    
    % Identify variable names dynamically
    vars_in_data = fieldnames(data);
    hypercube = data.(vars_in_data{1});
    vars_in_gt = fieldnames(gt_data);
    gt = gt_data.(vars_in_gt{1});
    
    class_names = {'Unclassified', 'Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn', ...
        'Grass-pasture', 'Grass-trees', 'Grass-pasture-mowed', 'Hay-windrowed', 'Oats', ...
        'Soybean-notill', 'Soybean-mintill', 'Soybean-clean', 'Wheat', 'Woods', ...
        'Bldg-Grass-Tree-Drives', 'Stone-Steel-Towers'};
    
    % Load Environmental Sensor Data from CSV file
    if ~exist(sensor_data_file, 'file')
        warning('Sensor data file not found. Proceeding without it.');
        sensor_data.soil_moisture = 0;
        sensor_data.temp_celsius = 0;
        sensor_data.humidity_percent = 0;
        sensor_data.next_7_day_forecast = 'Unknown';
    else
        T = readtable(sensor_data_file, 'VariableNamingRule','preserve');
        % Assumes CSV columns are: soil_moisture, temp_celsius, humidity_percent, next_7_day_forecast
        sensor_data.soil_moisture = T.soil_moisture(end); % Use most recent reading
        sensor_data.temp_celsius = T.temp_celsius(end);
        sensor_data.humidity_percent = T.humidity_percent(end);
        sensor_data.next_7_day_forecast = T.next_7_day_forecast{end};
        fprintf('Sensor data loaded from ''%s''.\n', sensor_data_file);
    end
end


function [cube_processed, num_good_bands] = preprocessData(hypercube)
    cube = double(hypercube);
    [~, ~, bands] = size(cube);
    bad_bands = [1:4, 108:112, 154:166, 220:bands];
    good_bands = setdiff(1:bands, bad_bands);
    cube = cube(:, :, good_bands);
    num_good_bands = length(good_bands);
    for b = 1:num_good_bands
        band_data = cube(:, :, b);
        min_val = min(band_data(:)); max_val = max(band_data(:));
        if max_val > min_val, cube(:, :, b) = (band_data - min_val) / (max_val - min_val); end
    end
    cube_processed = cube;
end


%% FEATURE EXTRACTION (MODIFIED FOR DATA FUSION)
function features = extractAllFeatures(cube, ground_truth, sensor_data)
    [height, width, bands] = size(cube);
    labeled_mask = ground_truth > 0;
    labeled_indices = find(labeled_mask);
    num_labeled = length(labeled_indices);
    fprintf('Extracting features from %d labeled pixels...\n', num_labeled);
    
    num_spectral = 50; num_spatial = 4; num_statistical = 8;
    num_sensor_features = 3; % soil_moisture, temp, humidity
    num_features = num_spectral + num_spatial + num_statistical + num_sensor_features;
    
    X_lab = zeros(num_labeled, num_features);
    Y_lab = ground_truth(labeled_indices);
    spectral_indices = round(linspace(1, bands, num_spectral));
    
    parfor i = 1:num_labeled
        [row, col] = ind2sub([height, width], labeled_indices(i));
        spectral_features = squeeze(cube(row, col, spectral_indices))';
        spatial_features = extract_spatial_features_simple(cube, row, col, spectral_indices);
        statistical_features = extract_statistical_features_simple(spectral_features);
        % Fused features: Combine image features with sensor data
        sensor_features = [sensor_data.soil_moisture, sensor_data.temp_celsius, sensor_data.humidity_percent];
        X_lab(i, :) = [spectral_features, spatial_features, statistical_features, sensor_features];
    end
    
    valid_rows = all(isfinite(X_lab), 2);
    X_lab = X_lab(valid_rows, :); Y_lab = Y_lab(valid_rows);
    
    [X_lab_norm, feature_means, feature_stds] = zscore(X_lab);
    feature_stds(feature_stds == 0) = 1;
    
    features.X = X_lab_norm; features.Y = categorical(Y_lab);
    features.means = feature_means; features.stds = feature_stds;
    features.spectral_indices = spectral_indices;
end


function spatial_features = extract_spatial_features_simple(cube, row, col, spectral_indices)
    [height, width, ~] = size(cube);
    window_size = 1;
    row_start = max(1, row - window_size); row_end = min(height, row + window_size);
    col_start = max(1, col - window_size); col_end = min(width, col + window_size);
    num_spatial_feats = 4; spatial_features = zeros(1, num_spatial_feats);
    for b = 1:num_spatial_feats
        band_idx = spectral_indices(b);
        neighborhood = cube(row_start:row_end, col_start:col_end, band_idx);
        spatial_features(b) = std(neighborhood(:), 1);
    end
end


function statistical_features = extract_statistical_features_simple(spectral_data)
    valid_data = spectral_data(isfinite(spectral_data));
    if isempty(valid_data), statistical_features = zeros(1, 8); return; end
    spectral_diff = diff(valid_data);
    statistical_features = [mean(valid_data), std(valid_data, 1), min(valid_data), max(valid_data), median(valid_data), range(valid_data), mean(abs(spectral_diff)), sum(spectral_diff > 0)];
    statistical_features(~isfinite(statistical_features)) = 0;
end


%% MODEL TRAINING AND VALIDATION
function [mean_accuracy, std_accuracy] = evaluateModelWithKFold(features, num_folds)
    X = features.X; Y = features.Y;
    cv = cvpartition(Y, 'KFold', num_folds);
    accuracies = zeros(num_folds, 1);
    parfor k = 1:num_folds
        fprintf('  Processing Fold %d of %d...\n', k, num_folds);
        X_train = X(training(cv, k), :); Y_train = Y(training(cv, k));
        X_test = X(test(cv, k), :); Y_test = Y(test(cv, k));
        trained_model_bundle = train_svm_pipeline(X_train, Y_train, false);
        X_test_pca = (X_test - trained_model_bundle.train_mean) * trained_model_bundle.pca_coeff;
        predictions = predict(trained_model_bundle.model, X_test_pca);
        accuracies(k) = mean(predictions == Y_test);
    end
    mean_accuracy = mean(accuracies); std_accuracy = std(accuracies);
end


function final_model = trainFinalModel(features)
    final_model = train_svm_pipeline(features.X, features.Y, true); 
    fprintf('Final model training complete.\n');
end


function model_bundle = train_svm_pipeline(X_train, Y_train, use_optimization)
    [pca_coeff, score_train, ~, ~, explained] = pca(X_train);
    num_components = find(cumsum(explained) >= 99.5, 1);
    if isempty(num_components), num_components = size(X_train, 2); end
    X_train_pca = score_train(:, 1:num_components);
    class_counts = countcats(Y_train); class_names = categories(Y_train);
    class_weights = sum(class_counts) ./ (numel(class_names) * class_counts);
    cost_matrix = (ones(numel(class_names)) - eye(numel(class_names))) .* class_weights';
    t = templateSVM('KernelFunction', 'rbf', 'Standardize', true);
    if use_optimization
        fprintf('  Training with automatic hyperparameter optimization...\n');
        svm_model = fitcecoc(X_train_pca, Y_train, 'Learners', t, 'Cost', cost_matrix, ...
            'OptimizeHyperparameters', {'BoxConstraint', 'KernelScale'}, ...
            'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName',...
            'expected-improvement-plus', 'ShowPlots', false, 'Verbose', 0));
    else
        svm_model = fitcecoc(X_train_pca, Y_train, 'Learners', t, 'Cost', cost_matrix);
    end
    model_bundle.model = svm_model;
    model_bundle.pca_coeff = pca_coeff(:, 1:num_components);
    model_bundle.train_mean = mean(X_train);
end


%% PREDICTION & VISUALIZATION
function [pred_map, overall_accuracy] = evaluate_and_display_results(cube, gt, model_bundle, features, class_names)
    pred_map = predict_full_map(cube, model_bundle, features);
    labeled_mask = gt > 0;
    correct_predictions = sum(gt(labeled_mask) == pred_map(labeled_mask));
    overall_accuracy = 100 * (correct_predictions / sum(labeled_mask(:)));
    fprintf('\n--- Final Prediction Map Results (on Training Data) ---\n');
    fprintf('Overall Accuracy on labeled pixels: %.2f%%\n', overall_accuracy);
    
    fig = figure('Name', 'Optimized Crop Monitoring Results', 'Position', [50, 50, 1200, 500], 'Visible', 'off');
    subplot(1, 2, 1); imagesc(gt); axis image off; title('Ground Truth');
    subplot(1, 2, 2); imagesc(pred_map); axis image off;
    title(sprintf('Prediction Map (%.2f%% Acc)', overall_accuracy));
    cmap = jet(max(gt(:)) + 1); colormap(gca, cmap);
    colorbar('Ticks', 1:length(class_names)-1, 'TickLabels', class_names(2:end));
    
    % Save the figure for the UI
    output_dir = fullfile(pwd, 'output');
    if ~exist(output_dir, 'dir'), mkdir(output_dir); end
    saveas(fig, fullfile(output_dir, 'prediction_maps.png'));
    fprintf('Prediction map image saved to output/prediction_maps.png\n');
end


function pred_map = predict_full_map(cube, model_bundle, features)
    [height, width, bands] = size(cube);
    pixel_data = reshape(cube, height * width, []);
    num_pixels = height * width;
    batch_size = 10000;
    all_predictions = zeros(num_pixels, 1);
    num_spectral = length(features.spectral_indices);
    if bands < num_spectral, spectral_indices = 1:bands; else, spectral_indices = features.spectral_indices; end
    
    num_sensor_features = 3;
    sensor_features_const = [features.means(end-num_sensor_features+1:end)];


    for i = 1:batch_size:num_pixels
        idx_end = min(i + batch_size - 1, num_pixels);
        batch_indices = i:idx_end;
        num_in_batch = length(batch_indices);
        spectral_batch = pixel_data(batch_indices, spectral_indices);
        other_features_batch = zeros(num_in_batch, 12);
        
        parfor k = 1:num_in_batch
            [row, col] = ind2sub([height, width], batch_indices(k));
            spec_feats_pixel = squeeze(cube(row, col, spectral_indices))';
            other_features_batch(k, :) = [extract_spatial_features_simple(cube, row, col, spectral_indices), extract_statistical_features_simple(spec_feats_pixel)];
        end
        
        sensor_data_batch = repmat(sensor_features_const, num_in_batch, 1);
        batch_features = [spectral_batch, other_features_batch, sensor_data_batch];
        batch_features_norm = (batch_features - features.means) ./ features.stds;
        batch_features_norm(~isfinite(batch_features_norm)) = 0;
        batch_features_pca = (batch_features_norm - model_bundle.train_mean) * model_bundle.pca_coeff;
        all_predictions(batch_indices) = predict(model_bundle.model, batch_features_pca);
    end
    if iscategorical(all_predictions), all_predictions = str2double(string(all_predictions)); end
    pred_map = reshape(all_predictions, height, width);
end


%% FUTURE RISK PREDICTION (MODIFIED FOR SENSOR INPUT)
function predictFutureConditions(health_map, sensor_data, class_names)
    fprintf('  Current Conditions: Soil Moisture %.0f%%, Temp %.0fC, Humidity %.0f%%\n', ...
        sensor_data.soil_moisture, sensor_data.temp_celsius, sensor_data.humidity_percent);
    fprintf('  Weather Forecast: %s\n', sensor_data.next_7_day_forecast);
    corn_classes = [2, 3, 4]; soybean_classes = [10, 11, 12];
    sensitive_crop_mask = ismember(health_map, [corn_classes, soybean_classes]);
    
    output_dir = fullfile(pwd, 'output');
    if ~exist(output_dir, 'dir'), mkdir(output_dir); end
    fid = fopen(fullfile(output_dir, 'predictions.txt'), 'w');


    if sensor_data.soil_moisture < 30 && strcmpi(sensor_data.next_7_day_forecast, 'No Rain')
        if sum(sensitive_crop_mask(:)) > 0
            msg1 = '[PREDICTION]: High risk of DROUGHT STRESS for Corn and Soybean areas.';
            msg2 = 'Recommendation: Prepare for irrigation within the next 48-72 hours.';
            fprintf('  %s\n  %s\n', msg1, msg2);
            fprintf(fid, '%s\n%s\n\n', msg1, msg2);
        end
    end
    if sensor_data.humidity_percent > 80 && sensor_data.temp_celsius > 28
        if sum(sensitive_crop_mask(:)) > 0
            msg1 = '[PREDICTION]: High risk of FUNGAL DISEASE for Corn and Soybean areas.';
            msg2 = 'Recommendation: Monitor crops for blight/mildew. Consider preventative spraying.';
            fprintf('  %s\n  %s\n', msg1, msg2);
            fprintf(fid, '%s\n%s\n', msg1, msg2);
        end
    end
    fclose(fid);
    fprintf('Future predictions saved to output/predictions.txt\n');
end