clc; clear; close all;

%% ========== KONFIGURĀCIJA ==========
baseFolder = './Audio';
fs         = 16000;
numFrames  = 100;
numCoeff   = 13;

allFolders = { ...
    'Elza1','Elza2','Elza3', ...
    'Kristofers1','Kristofers2', ...
    'Liva','Liva2','Liva3', ...
    'Masa','Nik', ...
    'Dana1','Dana2', ...
    'Olivers1','Olivers2','Olivers3', ...
    'Patricija1','Patricija2','Patricija3'};

%% ========== APMĀCĪBAS DATU IELĀDE ==========
fprintf('Sāk apmācību no %d mapēm...\n', length(allFolders));

trainData   = {};
trainLabels = [];

for f = 1:length(allFolders)
    folderPath = fullfile(baseFolder, allFolders{f});
    files      = dir(fullfile(folderPath, '*.wav'));

    fprintf('  Mape: %-20s | Faili: %d\n', allFolders{f}, length(files));

    for k = 1:length(files)
        filePath = fullfile(folderPath, files(k).name);
        [y, fs0] = audioread(filePath);

        if size(y,2) > 1,  y = mean(y,2);            end
        if fs0 ~= fs,      y = resample(y, fs, fs0);  end

        mfccFixed = extractMFCC_local(y, fs, numFrames, numCoeff);

        trainData{end+1}   = mfccFixed;                        %#ok<SAGROW>
        [~, name, ~]       = fileparts(files(k).name);
        digitVal           = str2double(name(1));
        trainLabels(end+1) = digitVal;                         %#ok<SAGROW>
    end
end

%% ========== 3D MATRICA ==========
numSamples  = length(trainData);
trainMatrix = zeros(numFrames, numCoeff, numSamples);
for i = 1:numSamples
    trainMatrix(:,:,i) = trainData{i};
end

fprintf('\nApmācība pabeigta! Paraugi: %d\n', numSamples);

%% ========== SAGLABĀ MODELI ==========
modelFile = 'digit_model.mat';
save(modelFile, 'trainMatrix', 'trainLabels', 'fs', 'numFrames', 'numCoeff');
fprintf('Modelis saglabāts: %s\n', modelFile);

%% =========================================================================
%% LOKĀLĀS FUNKCIJAS
%% =========================================================================

function mfccFixed = extractMFCC_local(y, fs, numFrames, numCoeff)
    y = y(:);
    if length(y) < 512
        y = [y; zeros(512 - length(y), 1)];
    end

    coeffs = mfcc(y, fs, 'OverlapLength', 256, 'FFTLength', 512);

    mfccFixed = zeros(numFrames, numCoeff);
    frames    = min(size(coeffs,1), numFrames);
    coeffs    = coeffs(1:frames, 1:numCoeff);
    mfccFixed(1:frames,:) = coeffs;

    mfccFixed = (mfccFixed - mean(mfccFixed(:))) / (std(mfccFixed(:)) + 1e-6);
end
