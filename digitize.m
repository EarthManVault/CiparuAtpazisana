clc; clear; close all;

%% ========== MODEĻA IELĀDE ==========
modelFile = 'digit_model.mat';

load(modelFile, 'trainMatrix', 'trainLabels', 'fs', 'numFrames', 'numCoeff');
fprintf('Modelis ielādēts: %s\n', modelFile);
fprintf('Apmācības paraugi: %d\n', size(trainMatrix, 3));

%% ========== IERAKSTA IELĀDE ==========
inputFile = 'test.wav';

[y, fs0] = audioread(inputFile);

% Stereo -> mono
if size(y,2) > 1
    y = mean(y, 2);
end

% Maina diskritizāciju ja vajadzīgs
if fs0 ~= fs
    y = resample(y, fs, fs0);
end

%% ========== SEGMENTU NOTEIKŠANA PĒC PAUZĒM ==========
segments = detectSegments(y, fs);

%% ========== KATRS SEGMENTS -> ATPAZĪŠANA ==========
recognizedDigits = zeros(1, length(segments));

fprintf('\n%-10s %-12s %-12s %-12s\n', 'Segments', 'Sākums(s)', 'Beigas(s)', 'Cipars');
fprintf('%s\n', repmat('-', 1, 50));

for i = 1:length(segments)
    segStart = segments(i).start;
    segEnd   = segments(i).stop;

    segAudio = y(segStart:segEnd);

    % MFCC ieguve
    testMFCC = extractMFCC_local(segAudio, fs, numFrames, numCoeff);

    % Atpazīšana ar DTW
    recognized = recognizeDigit_local(testMFCC, trainMatrix, trainLabels);

    recognizedDigits(i) = recognized;

    fprintf('%-10d %-12.3f %-12.3f %-12d\n', ...
        i, segStart/fs, segEnd/fs, recognized);
end

%% ========== REZULTĀTS ==========
fprintf('\n=========================================\n');
fprintf('ATPAZĪTIE CIPARI:\n');
fprintf('%s\n', repmat('-', 1, 40));

digitStr = sprintf('%d ', recognizedDigits);
fprintf('  Secība : %s\n', digitStr);
fprintf('  Skaitlis: %s\n', strrep(digitStr, ' ', ''));

fprintf('=========================================\n');

%% =========================================================================
%% FUNKCIJAS
%% =========================================================================

function segments = detectSegments(y, fs)
% Nosaka runas segmentus, balstoties uz enerģiju

    % Parametri
    frameSizeMs  = 20;    % Freima garums ms
    frameStepMs  = 10;    % Soļa garums ms
    silenceThresh = 0.02; % Enerģijas slieksnis
    minSilMs     = 400;   % Minimālā pauze ms, lai sadalītu
    minSegMs     = 200;    % Minimālais segmenta garums ms

    frameSize = round(frameSizeMs * fs / 1000);
    frameStep = round(frameStepMs * fs / 1000);
    minSilFr  = round(minSilMs / frameStepMs);
    minSegFr  = round(minSegMs / frameStepMs);

    % Enerģija katrā kadrā
    numFramesTotal = floor((length(y) - frameSize) / frameStep) + 1;
    energy = zeros(numFramesTotal, 1);

    for i = 1:numFramesTotal
        idx       = (i-1)*frameStep + 1;
        frame     = y(idx : idx+frameSize-1);
        energy(i) = sum(frame.^2) / frameSize;
    end

    % Normalizē enerģiju
    maxEnergy = max(energy);
    if maxEnergy > 0
        energy = energy / maxEnergy;
    end

    % runa(1) vai klusums(0)
    voiced = energy > silenceThresh;

    % Aiztaisām mazas klusuma periodus (< minSilFr freimi)
    voiced = closingOp(voiced, minSilFr);

    % Atrod segmentu robežas
    segments = struct('start', {}, 'stop', {});

    inSeg    = false;
    segStart = 1;

    for i = 1:length(voiced)
        if ~inSeg && voiced(i)
            inSeg    = true;
            segStart = i;
        elseif inSeg && ~voiced(i)
            segLen = i - segStart;
            if segLen >= minSegFr
                % Pārvērš atpakaļ uz sampļiem
                sStart = max(1, (segStart-1)*frameStep + 1);
                sStop  = min(length(y), (i-1)*frameStep + frameSize);
                segments(end+1).start = sStart; %#ok<AGROW>
                segments(end).stop    = sStop;
            end
            inSeg = false;
        end
    end

    % Pēdējais segments
    if inSeg
        segLen = length(voiced) - segStart;
        if segLen >= minSegFr
            sStart = max(1, (segStart-1)*frameStep + 1);
            sStop  = length(y);
            segments(end+1).start = sStart; %#ok<AGROW>
            segments(end).stop    = sStop;
        end
    end
end

% -------------------------------------------------------------------------
function v = closingOp(v, halfWin)
% Aizver mazus klusuma periodus
    n = length(v);
    for i = 1:n
        if v(i) == 0
            % Pārbaudam vai ap šo caurdubes posmu abu pušu ir runa
            left  = any(v(max(1,i-halfWin):i));
            right = any(v(i:min(n,i+halfWin)));
            if left && right
                v(i) = 1;
            end
        end
    end
end

% -------------------------------------------------------------------------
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

% -------------------------------------------------------------------------
function digit = recognizeDigit_local(testMFCC, trainMatrix, trainLabels)
    minDist    = 1e9;
    digit      = -1;
    numSamples = size(trainMatrix, 3);

    for i = 1:numSamples
        ref = trainMatrix(:,:,i);
        D   = dtw_custom_local(testMFCC', ref', 20);
        if D < minDist
            minDist = D;
            digit   = trainLabels(i);
        end
    end
end

% -------------------------------------------------------------------------
function dist = dtw_custom_local(X, Y, w)
    n = size(X, 2);
    m = size(Y, 2);
    w = max(w, abs(n - m));

    DTW      = ones(n+1, m+1) * 1e9;
    DTW(1,1) = 0;

    for i = 2:n+1
        for j = max(2, i-w) : min(m+1, i+w)
            cost     = norm(X(:,i-1) - Y(:,j-1));
            DTW(i,j) = cost + min([DTW(i-1,j), DTW(i,j-1), DTW(i-1,j-1)]);
        end
    end

    dist = DTW(n+1, m+1);
end
