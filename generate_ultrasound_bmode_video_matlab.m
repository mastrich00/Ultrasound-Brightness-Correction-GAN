function generate_ultrasound_bmode_video_matlab()
%GENERATE_ULTRASOUND_BMODE_VIDEO_MATLAB
% Field II simulation of a carotid short-axis B-mode cine loop
% using an L11-5V-like linear probe model.
%
% Requirements:
%   - Field II must be installed and on MATLAB path.
%   - Signal Processing Toolbox is recommended for HILBERT.
%
% Output:
%   - MP4 video written to the current folder.
%
% Notes:
%   - Coordinates follow the ultrasound convention here:
%       x: lateral, y: elevation, z: depth (positive downward)
%   - The transducer is at z = 0, imaging into +z direction.

%% ------------------------------------------------------------------------
%  Simulation configuration
%  ------------------------------------------------------------------------
cfg = struct();

% Speed of sound and sampling
cfg.c0 = 1540;                    % [m/s]
cfg.fs = 100e6;                   % [Hz] RF sampling frequency

% L11-5V-like linear probe (typical values)
cfg.fc = 7.5e6;                   % [Hz] center frequency (within 5-11 MHz family)
cfg.nElements = 128;              % total elements
cfg.pitch = 0.30e-3;              % [m]
cfg.kerf = 0.03e-3;               % [m]
cfg.elemWidth = cfg.pitch - cfg.kerf; % [m]
cfg.elemHeight = 5.0e-3;          % [m] elevation height
cfg.elevFocus = 20e-3;            % [m] elevation lens focus
cfg.nSubX = 1;                    % mathematical sub-divisions
cfg.nSubY = 4;

% Imaging geometry
cfg.zMin = 2e-3;                  % [m]
cfg.zMax = 45e-3;                 % [m]
cfg.xMin = -19e-3;                % [m]
cfg.xMax =  19e-3;                % [m]

% B-mode line acquisition
cfg.nLines = 96;
cfg.nActiveTx = 48;
cfg.nActiveRx = 64;
cfg.txFocusDepth = 25e-3;         % [m]
cfg.rxUseDynamicFocus = true;     % dynamic receive focus if supported
cfg.rxFocusZones = [10 16 24 34 44] * 1e-3;  % fallback multi-zone receive focus

% Phantom / speckle
cfg.nTissueScatterers = 65000;
cfg.vesselCenterX = 0.0e-3;       % [m]
cfg.vesselCenterZ = 22e-3;        % [m]
cfg.vesselRadius0 = 3.4e-3;       % [m] carotid lumen radius
cfg.vesselWallThickness = 0.55e-3;% [m]
cfg.nWallScatterers = 4500;
cfg.posteriorEnhancementGain = 1.6;

% Frame / video configuration
cfg.nFrames = 24;
cfg.frameRate = 12;               % [fps]
cfg.dynamicRangeDb = 58;          % [dB] log compression range
cfg.outputVideo = 'fieldii_carotid_short_axis.mp4';

% Display sampling (uniform depth grid for stable frame size)
cfg.nDisplayDepth = 512;
cfg.depthDisplay = linspace(cfg.zMin, cfg.zMax, cfg.nDisplayDepth).';

rng(7);                            % reproducible sequence

%% ------------------------------------------------------------------------
%  Field II initialization
%  ------------------------------------------------------------------------
if exist('field_init', 'file') ~= 2
    error('Field II was not found on the MATLAB path.');
end

field_init(0);
set_field('c', cfg.c0);
set_sampling(cfg.fs);

%% ------------------------------------------------------------------------
%  Transducer setup
%  ------------------------------------------------------------------------
txAperture = xdc_linear_array( ...
    cfg.nElements, ...
    cfg.elemWidth, ...
    cfg.elemHeight, ...
    cfg.kerf, ...
    cfg.nSubX, ...
    cfg.nSubY, ...
    [0 0 cfg.elevFocus]);

rxAperture = xdc_linear_array( ...
    cfg.nElements, ...
    cfg.elemWidth, ...
    cfg.elemHeight, ...
    cfg.kerf, ...
    cfg.nSubX, ...
    cfg.nSubY, ...
    [0 0 cfg.elevFocus]);

% Impulse response: Gaussian-windowed sinusoid around fc
tImpulse = (-2.5/cfg.fc : 1/cfg.fs : 2.5/cfg.fc).';
sigma = 0.45 / cfg.fc;
impulseResponse = sin(2*pi*cfg.fc*tImpulse) .* exp(-(tImpulse.^2)/(2*sigma^2));
impulseResponse = impulseResponse / max(abs(impulseResponse));
impulseResponse = reshape(impulseResponse, 1, []);  % Field II expects row

% Excitation: short burst (2 cycles) to mimic pulsed imaging
tExc = (0 : 1/cfg.fs : 2/cfg.fc).';
excitation = sin(2*pi*cfg.fc*tExc) .* local_hann(numel(tExc));
excitation = reshape(excitation, 1, []);            % Field II expects row

xdc_impulse(txAperture, impulseResponse);
xdc_impulse(rxAperture, impulseResponse);
xdc_excitation(txAperture, excitation);

elementX = ((1:cfg.nElements) - (cfg.nElements + 1)/2) * cfg.pitch;
lineX = linspace(cfg.xMin, cfg.xMax, cfg.nLines);

%% ------------------------------------------------------------------------
%  Scatterer generation (static tissue cloud)
%  ------------------------------------------------------------------------
% Dense random scatterers generate speckle in tissue. The lumen is imposed
% frame-by-frame by suppressing scatterers inside a pulsating circular vessel.
base = generate_base_tissue_scatterers(cfg);

%% ------------------------------------------------------------------------
%  Video rendering setup
%  ------------------------------------------------------------------------
videoObj = VideoWriter(cfg.outputVideo, 'MPEG-4');
videoObj.FrameRate = cfg.frameRate;
videoObj.Quality = 95;
open(videoObj);

fig = figure('Color', 'k', 'Position', [80 80 920 700]);
ax = axes('Parent', fig, 'Color', 'k');
colormap(ax, gray(256));

%% ------------------------------------------------------------------------
%  Frame simulation loop
%  ------------------------------------------------------------------------
for frameIdx = 1:cfg.nFrames
    % Pulsatile radius variation (roughly one cycle across clip)
    phase = 2*pi*(frameIdx - 1) / max(cfg.nFrames - 1, 1);
    radiusNow = cfg.vesselRadius0 * (1 + 0.10*sin(phase));

    % Generate frame scatterers: lumen + wall + posterior enhancement
    [scatterPos, scatterAmp] = generate_frame_scatterers(base, cfg, radiusNow);

    %% --------------------------------------------------------------------
    %  RF data acquisition + line-by-line beamforming in Field II
    %  --------------------------------------------------------------------
    [rfData, depthRf] = acquire_rf_frame( ...
        txAperture, rxAperture, scatterPos, scatterAmp, ...
        lineX, elementX, cfg);

    %% --------------------------------------------------------------------
    %  Image processing: envelope detection + log compression
    %  --------------------------------------------------------------------
    bmodeFrame = rf_to_bmode(rfData, depthRf, cfg);

    %% --------------------------------------------------------------------
    %  Display and write video frame
    %  --------------------------------------------------------------------
    imagesc(ax, lineX*1e3, cfg.depthDisplay*1e3, bmodeFrame, [0 1]);
    set(ax, 'YDir', 'reverse');
    axis(ax, 'image');
    axis(ax, 'tight');
    xlabel(ax, 'Lateral position (mm)', 'Color', 'w');
    ylabel(ax, 'Depth (mm)', 'Color', 'w');
    title(ax, sprintf('Field II carotid short-axis B-mode (Frame %d/%d)', ...
        frameIdx, cfg.nFrames), 'Color', 'w');
    set(ax, 'XColor', 'w', 'YColor', 'w', 'FontSize', 11);
    drawnow;

    writeVideo(videoObj, getframe(fig));
    fprintf('Frame %d/%d complete.\n', frameIdx, cfg.nFrames);
end

close(videoObj);

% Cleanup Field II objects
xdc_free(txAperture);
xdc_free(rxAperture);
field_end;

fprintf('Saved video: %s\n', fullfile(pwd, cfg.outputVideo));

end

function base = generate_base_tissue_scatterers(cfg)
%GENERATE_BASE_TISSUE_SCATTERERS
% Creates static tissue scatterers that will form speckle texture.

n = cfg.nTissueScatterers;

base.x = cfg.xMin + (cfg.xMax - cfg.xMin) * rand(n, 1);
base.z = cfg.zMin + (cfg.zMax - cfg.zMin) * rand(n, 1);
base.y = (rand(n, 1) - 0.5) * 1.0e-3; % thin elevational slab

% Depth-dependent echogenicity for tissue realism:
% superficial layer brighter, deeper layer slightly dimmer.
ampScale = ones(n, 1);
ampScale(base.z < 6e-3) = 1.8;
ampScale(base.z > 32e-3) = 0.8;

% Rayleigh-like scatterer statistics from Gaussian amplitudes.
amp = randn(n, 1) .* ampScale;

% Mild attenuation with depth.
atten = exp(-15 * (base.z - cfg.zMin));
base.amp = amp .* atten;
end

function [scatterPos, scatterAmp] = generate_frame_scatterers(base, cfg, radiusNow)
%GENERATE_FRAME_SCATTERERS
% Applies pulsating circular lumen + bright wall to base tissue scatterers.

x = base.x;
z = base.z;

% Circular carotid lumen (anechoic)
lumenMask = (x - cfg.vesselCenterX).^2 + (z - cfg.vesselCenterZ).^2 <= radiusNow^2;

amp = base.amp;
amp(lumenMask) = 0.02 * amp(lumenMask); % near-anechoic lumen

% Posterior acoustic enhancement below lumen
posteriorMask = abs(x - cfg.vesselCenterX) <= 0.9*radiusNow & ...
                z > (cfg.vesselCenterZ + radiusNow) & ...
                z < (cfg.vesselCenterZ + 3.2*radiusNow);
amp(posteriorMask) = cfg.posteriorEnhancementGain * amp(posteriorMask);

% Vessel wall scatterers: dense annulus around lumen boundary
nw = cfg.nWallScatterers;
theta = 2*pi*rand(nw, 1);
rWall = radiusNow + cfg.vesselWallThickness * (0.9 + 0.2*randn(nw, 1));
xWall = cfg.vesselCenterX + rWall .* cos(theta);
zWall = cfg.vesselCenterZ + rWall .* sin(theta);
yWall = (rand(nw, 1) - 0.5) * 0.6e-3;

inside = xWall >= cfg.xMin & xWall <= cfg.xMax & ...
         zWall >= cfg.zMin & zWall <= cfg.zMax;

xWall = xWall(inside);
zWall = zWall(inside);
yWall = yWall(inside);
ampWall = 4.2 * randn(numel(xWall), 1);

scatterPos = [
    [x,      base.y, z];
    [xWall,  yWall,  zWall]
];

scatterAmp = [amp; ampWall];
end

function [rfData, depthRf] = acquire_rf_frame(txAperture, rxAperture, ...
    scatterPos, scatterAmp, lineX, elementX, cfg)
%ACQUIRE_RF_FRAME
% Line-by-line RF simulation with focused transmit and dynamic receive.

nLines = numel(lineX);
rfCell = cell(nLines, 1);
tStart = zeros(nLines, 1);

for lineIdx = 1:nLines
    xLine = lineX(lineIdx);

    % Center each aperture on current beam line
    xdc_center_focus(txAperture, [xLine 0 0]);
    xdc_center_focus(rxAperture, [xLine 0 0]);

    % Transmit focus (single fixed focal depth)
    xdc_focus(txAperture, 0, [xLine 0 cfg.txFocusDepth]);

    % Receive focusing: dynamic if available, fallback to multi-zone
    if cfg.rxUseDynamicFocus
        try
            xdc_dynamic_focus(rxAperture, 0, 0, 0);
        catch
            rxTimes = [0; 2*cfg.rxFocusZones(1:end-1).' / cfg.c0];
            rxPoints = [ ...
                xLine*ones(numel(cfg.rxFocusZones),1), ...
                zeros(numel(cfg.rxFocusZones),1), ...
                cfg.rxFocusZones(:)];
            xdc_focus(rxAperture, rxTimes, rxPoints);
        end
    else
        rxTimes = [0; 2*cfg.rxFocusZones(1:end-1).' / cfg.c0];
        rxPoints = [ ...
            xLine*ones(numel(cfg.rxFocusZones),1), ...
            zeros(numel(cfg.rxFocusZones),1), ...
            cfg.rxFocusZones(:)];
        xdc_focus(rxAperture, rxTimes, rxPoints);
    end

    % Sliding active aperture with smooth apodization
    txApo = local_sliding_apodization(xLine, elementX, cfg.nActiveTx);
    rxApo = local_sliding_apodization(xLine, elementX, cfg.nActiveRx);
    xdc_apodization(txAperture, 0, txApo);
    xdc_apodization(rxAperture, 0, rxApo);

    % RF channel data acquisition for current A-line
    [rfLine, t0] = calc_scat(txAperture, rxAperture, scatterPos, scatterAmp);
    if size(rfLine, 2) > 1
        rfLine = sum(rfLine, 2);
    end

    rfCell{lineIdx} = rfLine(:);
    tStart(lineIdx) = t0;
end

% Align A-lines in time
tRef = min(tStart);
sampleOffset = round((tStart - tRef) * cfg.fs);
nSamples = 0;
for lineIdx = 1:nLines
    nSamples = max(nSamples, sampleOffset(lineIdx) + numel(rfCell{lineIdx}));
end

rfData = zeros(nSamples, nLines, 'single');
for lineIdx = 1:nLines
    idx = sampleOffset(lineIdx) + (1:numel(rfCell{lineIdx}));
    rfData(idx, lineIdx) = rfData(idx, lineIdx) + single(rfCell{lineIdx});
end

tAxis = tRef + (0:nSamples-1).' / cfg.fs;
depthRf = cfg.c0 * tAxis / 2;
end

function bmodeFrame = rf_to_bmode(rfData, depthRf, cfg)
%RF_TO_BMODE
% Envelope detection, depth interpolation, and log compression.

% Keep only desired imaging depth range
valid = depthRf >= cfg.zMin & depthRf <= cfg.zMax;
rf = rfData(valid, :);
z = depthRf(valid);

% Simple time-gain compensation (counteracts depth attenuation)
tgc = exp(22 * (z - cfg.zMin));
rf = rf .* tgc;

% Envelope detection
env = abs(hilbert(double(rf)));

% Interpolate to constant display depth grid
envDisp = interp1(z, env, cfg.depthDisplay, 'linear', 0);

% Normalize and log compress
envDisp = envDisp / (max(envDisp(:)) + eps);
imgDb = 20 * log10(envDisp + eps);
imgDb = max(imgDb, -cfg.dynamicRangeDb);
bmodeFrame = (imgDb + cfg.dynamicRangeDb) / cfg.dynamicRangeDb;

% Mild lateral smoothing for scan-like texture
kernel = [0.20 0.60 0.20];
bmodeFrame = conv2(bmodeFrame, kernel, 'same');
end

function apo = local_sliding_apodization(xLine, elementX, nActive)
%LOCAL_SLIDING_APODIZATION
% Creates a Hann-weighted active aperture centered on current beam line.

nElements = numel(elementX);
[~, centerIdx] = min(abs(elementX - xLine));

iStart = max(1, centerIdx - floor(nActive/2));
iEnd = min(nElements, iStart + nActive - 1);
iStart = max(1, iEnd - nActive + 1);

nWin = iEnd - iStart + 1;
w = local_hann(nWin).';

apo = zeros(1, nElements);
apo(iStart:iEnd) = w;
end

function w = local_hann(n)
%LOCAL_HANN
% Toolbox-independent Hann window.
if n <= 1
    w = ones(n, 1);
    return;
end
k = (0:n-1).';
w = 0.5 - 0.5*cos(2*pi*k/(n-1));
end
