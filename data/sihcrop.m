%% -------------------------------------------------------------------- %%
%            FINAL CROP MONITORING & PREDICTION SYSTEM                %
%----------------------------------------------------------------------%%
% This script is the final version for the AI-powered crop monitoring
% system, enhanced to integrate hyperspectral and ground sensor data.
%
% Workflow:
% 1.  Loads hyperspectral and ground truth data from local files.
% 2.  Trains an optimized Support Vector Machine (SVM) model for crop classification.
% 3.  Loads and PROCESSES the USER-PROVIDED sensor data to train a Random Forest model for risk prediction.
% 4.  Evaluates the performance of the Random Forest model.
% 5.  Generates a prediction map image ('prediction_maps.png').
% 6.  Analyzes environmental data and saves the results for the dashboard.
%
% Version: 8.7 (Dashboard Ready)
% Date: 21-Sep-2025
%% -------------------------------------------------------------------- %%
clear; clc; close all;
%% =================== CONFIGURATION ===================
dataset_name = 'IndianPines';
num_folds = 10; % Using 10 folds for robust validation
%% =================== STEP 1: TRAIN CROP CLASSIFICATION MODEL ===================
fprintf('--- STEP 1: CROP CLASSIFICATION MODEL TRAINING ---\n');
% --- Data Loading & Preprocessing ---
% *** USER ACTION REQUIRED: SET YOUR FILE PATHS HERE ***
hyperspectral_file = fullfile('data', 'Indian_pines_corrected.mat');
ground_truth_file = fullfile('data', 'Indian_pines_gt.mat');
sensor_data_file = fullfile('data', 'sensor_data.csv'); % Contains latest sensor readings
[hypercube, gt, class_names, latest_sensor_data] = loadData(hyperspectral_file, ground_truth_file, sensor_data_file);
fprintf('Datasets loaded successfully.\n');
[cube_processed, ~] = preprocessData(hypercube);
fprintf('Preprocessing complete.\n');
% --- Feature Engineering (with Sensor Data Fusion) ---
features = extractAllFeatures(cube_processed, gt, latest_sensor_data);
% --- Model Validation (K-Fold) ---
fprintf('\n--- Starting %d-Fold Cross-Validation ---\n', num_folds);
[mean_accuracy, std_accuracy] = evaluateModelWithKFold(features, num_folds);
fprintf('\n--- K-Fold Cross-Validation Summary ---\n');
fprintf('SVM Model Performance: %.2f%% (+/- %.2f%%)\n', mean_accuracy * 100, std_accuracy * 100);
% --- Final Model Training ---
fprintf('\n--- Training Final Optimized SVM Model on 100%% of Labeled Data ---\n');
final_svm_model = trainFinalModel(features);
% --- Visualization & Saving of Training Results ---
[prediction_map, overall_accuracy] = evaluate_and_display_results(cube_processed, gt, final_svm_model, features, class_names);
fprintf('--- CROP CLASSIFICATION MODEL TRAINING COMPLETE ---\n');
%% =================== STEP 2: TRAIN FUTURE RISK PREDICTION MODEL ===================
fprintf('\n--- STEP 2: FUTURE RISK PREDICTION MODEL TRAINING (RANDOM FOREST) ---\n');
% --- Load and Process Sensor Data from the user-provided file ---
% This function now creates the training data directly from sensor_data.csv
processed_sensor_data = createHistoricalDataFromSensor(sensor_data_file);
% --- Train and Evaluate the Random Forest Model ---
[risk_prediction_model, model_stats] = trainRiskPredictionModel(processed_sensor_data);
fprintf('\n--- Random Forest Model Evaluation ---\n');
fprintf('  Overall Accuracy: %.2f%%\n', model_stats.Accuracy * 100);
fprintf('  Confusion Matrix:\n');
disp(model_stats.ConfusionMatrix);
fprintf('  Class Order: %s\n', strjoin(model_stats.ClassOrder, ', '));
fprintf('--- RISK PREDICTION MODEL TRAINING COMPLETE ---\n');
%% =================== STEP 3: PREDICT FUTURE CONDITIONS ===================
fprintf('\n--- STEP 3: PREDICTING FUTURE CONDITIONS ---\n');
% --- Predict Future Risks Using Trained RF Model & Save for UI ---
% MODIFIED: Pass the final SVM model's overall accuracy to the function.
predictAndSaveForDashboard(risk_prediction_model, processed_sensor_data, model_stats, overall_accuracy);
fprintf('\n--- SCRIPT COMPLETE ---\n');
fprintf('All output files have been generated in the ''output'' directory.\n');
fprintf('You can now view the results by opening your dashboard HTML file.\n');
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
    else
        T = readtable(sensor_data_file, 'VariableNamingRule','preserve');
        % Assumes CSV columns are: soil_moisture, temp_celsius, humidity_percent
        sensor_data.soil_moisture = T.soil_moisture(end); % Use most recent reading
        sensor_data.temp_celsius = T.temp_celsius(end);
        sensor_data.humidity_percent = T.humidity_percent(end);
        fprintf('Latest sensor data loaded from ''%s''.\n', sensor_data_file);
    end
end
function T = createHistoricalDataFromSensor(file_path)
    % This function loads sensor data, processes it to create a 'risk_event'
    % column, and prepares it for training the risk prediction model.
    if ~exist(file_path, 'file')
        error('Sensor data file not found at ''%s''. Please provide this file in the ''data'' directory.', file_path);
    else
        fprintf('Loading and processing sensor data from ''%s'' for risk model training.\n', file_path);
        T_raw = readtable(file_path);
        
        % --- IMPORTANT: Check if the user's CSV has the required columns ---
        required_columns = {'date', 'time', 'temp_celsius', 'humidity_percent', 'soil_moisture', 'next_7_day_forecast'};
        if ~all(ismember(required_columns, T_raw.Properties.VariableNames))
            error('The sensor_data.csv file must contain the following columns: %s', strjoin(required_columns, ', '));
        end
        
        % Combine date and time to create a timestamp
        if iscell(T_raw.date)
            datetime_str = strcat(T_raw.date, {' '}, T_raw.time);
        else
            datetime_str = string(T_raw.date) + " " + string(T_raw.time);
        end
        T_raw.timestamp = datetime(datetime_str, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
        
        % --- Generate the 'risk_event' Target Variable ---
        num_rows = height(T_raw);
        risk_events = cell(num_rows, 1);
        
        for i = 1:num_rows
            forecast = T_raw.next_7_day_forecast{i};
            moisture = T_raw.soil_moisture(i);
            
            if strcmpi(forecast, 'Heavy Rain')
                risk_events{i} = 'Fungal';
            elseif strcmpi(forecast, 'No Rain') && moisture < 40
                risk_events{i} = 'Drought';
            else
                risk_events{i} = 'None';
            end
        end
        
        T_raw.risk_event = categorical(risk_events);
        
        % --- Create the final table for the model ---
        T = T_raw(:, {'timestamp', 'temp_celsius', 'humidity_percent', 'soil_moisture', 'risk_event'});
        fprintf('Successfully processed sensor data and created ''risk_event'' target variable.\n');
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
%% FEATURE EXTRACTION (SVM)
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
%% SVM MODEL TRAINING AND VALIDATION
function [mean_accuracy, std_accuracy] = evaluateModelWithKFold(features, num_folds)
    X = features.X; Y = features.Y;
    cv = cvpartition(Y, 'KFold', num_folds);
    accuracies = zeros(num_folds, 1);
    parfor k = 1:num_folds
        fprintf('  Processing SVM Fold %d of %d...\n', k, num_folds);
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
    fprintf('Final SVM model training complete.\n');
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
        fprintf('  Training SVM with automatic hyperparameter optimization...\n');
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
%% RANDOM FOREST MODEL TRAINING AND EVALUATION
function [trained_model, model_stats] = trainRiskPredictionModel(processed_sensor_data)
    fprintf('  Starting Random Forest model training with advanced features...\n');
    % --- Feature Engineering for Time-Series Data ---
    data = processed_sensor_data;
    
    % --- Mean, Volatility, and Change Features ---
    data.temp_3day_avg = movmean(data.temp_celsius, [days(2) 0], 'omitnan', 'SamplePoints', data.timestamp);
    data.humidity_3day_avg = movmean(data.humidity_percent, [days(2) 0], 'omitnan', 'SamplePoints', data.timestamp);
    data.moisture_3day_avg = movmean(data.soil_moisture, [days(2) 0], 'omitnan', 'SamplePoints', data.timestamp);
    data.temp_3day_std = movstd(data.temp_celsius, [days(2) 0], 'omitnan', 'SamplePoints', data.timestamp);
    data.humidity_3day_std = movstd(data.humidity_percent, [days(2) 0], 'omitnan', 'SamplePoints', data.timestamp);
    data.moisture_3day_std = movstd(data.soil_moisture, [days(2) 0], 'omitnan', 'SamplePoints', data.timestamp);
    data.temp_change_1day = [0; diff(data.temp_celsius)];
    
    % --- Cyclical Time Features ---
    hour_of_day = hour(data.timestamp);
    data.hour_sin = sin(2 * pi * hour_of_day / 24);
    data.hour_cos = cos(2 * pi * hour_of_day / 24);
    % *** CORRECTED: Manually create lag features by shifting the array ***
    data.temp_lag_1 = [NaN; data.temp_celsius(1:end-1)];
    data.humidity_lag_1 = [NaN; data.humidity_percent(1:end-1)];
    data.soil_moisture_lag_1 = [NaN; data.soil_moisture(1:end-1)];
    
    % --- Prepare features (X) and labels (Y) ---
    feature_names = {'temp_celsius', 'humidity_percent', 'soil_moisture', ...
                     'temp_3day_avg', 'humidity_3day_avg', 'moisture_3day_avg', ...
                     'temp_3day_std', 'humidity_3day_std', 'moisture_3day_std', ...
                     'temp_change_1day', 'hour_sin', 'hour_cos', ...
                     'temp_lag_1', 'humidity_lag_1', 'soil_moisture_lag_1'};
    X = data{:, feature_names};
    Y = data.risk_event;
    
    % Handle potential NaNs from feature engineering (first few rows)
    valid_rows = all(~isnan(X), 2);
    X = X(valid_rows, :);
    Y = Y(valid_rows, :);
    
    % --- Split Data and Train Model ---
    cv = cvpartition(Y, 'HoldOut', 0.2); % 80% train, 20% test
    X_train = X(training(cv), :);
    Y_train = Y(training(cv));
    X_test = X(test(cv), :);
    Y_test = Y(test(cv));
    
    fprintf('  Training on %d samples, testing on %d samples.\n', size(X_train, 1), size(X_test, 1));
    
    % --- Train a Random Forest model WITH AUTOMATIC HYPERPARAMETER TUNING ---
    fprintf('  Starting hyperparameter optimization for Random Forest... (This may take a few minutes)\n');
    rf_model = fitcensemble(X_train, Y_train, 'Method', 'Bag', ...
        'OptimizeHyperparameters', 'auto', ...
        'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName', 'expected-improvement-plus', 'ShowPlots', false, 'Verbose', 0));
    fprintf('  Optimization complete.\n');
    % --- Evaluate the model ---
    predictions = predict(rf_model, X_test);
    accuracy = mean(predictions == Y_test);
    conf_matrix = confusionmat(Y_test, predictions, 'Order', categories(Y_test));
    
    % Return trained model and stats
    trained_model.model = rf_model;
    trained_model.feature_names = feature_names;
    model_stats.Accuracy = accuracy;
    model_stats.ConfusionMatrix = conf_matrix;
    model_stats.ClassOrder = categories(Y_test)';
end
%% PREDICTION & VISUALIZATION
function [pred_map, overall_accuracy] = evaluate_and_display_results(cube, gt, model_bundle, features, class_names)
    pred_map = predict_full_map(cube, model_bundle, features);
    labeled_mask = gt > 0;
    correct_predictions = sum(gt(labeled_mask) == pred_map(labeled_mask));
    overall_accuracy = 100 * (correct_predictions / sum(labeled_mask(:)));
    fprintf('\n--- Final SVM Prediction Map Results ---\n');
    fprintf('Overall Accuracy on labeled pixels: %.2f%%\n', overall_accuracy);
    
    fig = figure('Name', 'Optimized Crop Monitoring Results', 'Position', [50, 50, 1200, 500], 'Visible', 'off');
    subplot(1, 2, 1); imagesc(gt); axis image off; title('Ground Truth');
    subplot(1, 2, 2); imagesc(pred_map); axis image off;
    title(sprintf('SVM Prediction Map (%.2f%% Acc)', overall_accuracy));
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
    if bands < length(features.spectral_indices), spectral_indices = 1:bands; else, spectral_indices = features.spectral_indices; end
    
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
         batch_features_norm(~isfinite(batch_features_norm)) = 0;
        batch_features_pca = (batch_features_norm - model_bundle.train_mean) * model_bundle.pca_coeff;
        all_predictions(batch_indices) = predict(model_bundle.model, batch_features_pca);
    end
    if iscategorical(all_predictions), all_predictions = str2double(string(all_predictions)); end
    pred_map = reshape(all_predictions, height, width);
end
%% MINOR CHANGE: FINAL FUNCTION MODIFIED FOR DASHBOARD
function predictAndSaveForDashboard(risk_prediction_model, processed_sensor_data, model_stats, svm_accuracy)
    fprintf('  Using trained Random Forest to predict future risks...\n');
    
    % --- Prepare latest data for prediction ---
    if height(processed_sensor_data) < 3
        error('Not enough sensor data to make a prediction. Need at least 3 data points.');
    end
    latest_data = processed_sensor_data(end-2:end, :);
    
    % --- Create all features for prediction ---
    temp_3day_avg = mean(latest_data.temp_celsius);
    humidity_3day_avg = mean(latest_data.humidity_percent);
    moisture_3day_avg = mean(latest_data.soil_moisture);
    temp_3day_std = std(latest_data.temp_celsius);
    humidity_3day_std = std(latest_data.humidity_percent);
    moisture_3day_std = std(latest_data.soil_moisture);
    temp_change_1day = latest_data.temp_celsius(end) - latest_data.temp_celsius(end-1);
    latest_hour = hour(latest_data.timestamp(end));
    hour_sin = sin(2 * pi * latest_hour / 24);
    hour_cos = cos(2 * pi * latest_hour / 24);
    temp_lag_1 = latest_data.temp_celsius(end-1);
    humidity_lag_1 = latest_data.humidity_percent(end-1);
    soil_moisture_lag_1 = latest_data.soil_moisture(end-1);
    
    prediction_features = [latest_data.temp_celsius(end), latest_data.humidity_percent(end), latest_data.soil_moisture(end), ...
                           temp_3day_avg, humidity_3day_avg, moisture_3day_avg, ...
                           temp_3day_std, humidity_3day_std, moisture_3day_std, ...
                           temp_change_1day, hour_sin, hour_cos, ...
                           temp_lag_1, humidity_lag_1, soil_moisture_lag_1];
    
    % --- Make Prediction ---
    predicted_risk_cat = predict(risk_prediction_model.model, prediction_features);
    predicted_risk = char(predicted_risk_cat);
    % --- Generate Recommendation ---
    recommendation = 'Recommendation: Conditions appear stable. Continue standard monitoring.';
    if strcmp(predicted_risk, 'Drought'), recommendation = 'Recommendation: High risk of DROUGHT STRESS. Prepare for irrigation within the next 48-72 hours.';
    elseif strcmp(predicted_risk, 'Fungal'), recommendation = 'Recommendation: High risk of FUNGAL DISEASE. Monitor crops for blight/mildew and consider preventative spraying.'; end
    
    fprintf('  MODEL PREDICTION: The risk for the next 24-48 hours is ''%s''.\n', predicted_risk);
    % --- Create Struct for JSON export ---
    dashboard_data = struct();
    dashboard_data.risk_model_accuracy = round(model_stats.Accuracy * 100, 2);
    dashboard_data.svm_model_accuracy = round(svm_accuracy, 2); % MODIFIED: Add SVM accuracy to the struct
    dashboard_data.primary_risk = struct(...
        'type', predicted_risk, ...
        'recommendation', recommendation ...
    );
    
    % --- Encode to JSON and Save ---
    json_text = jsonencode(dashboard_data, "PrettyPrint", true);
    output_dir = fullfile(pwd, 'output');
    if ~exist(output_dir, 'dir'), mkdir(output_dir); end
    fid = fopen(fullfile(output_dir, 'dashboard_data.json'), 'w');
    fprintf(fid, '%s', json_text);
    fclose(fid);
    fprintf('Dashboard data saved to output/dashboard_data.json\n');
end