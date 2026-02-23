function [A_total, E_total, T_total, A_analog_patch, E_analog_patch, T_analog_patch] = patch_analog_version(patch_size, multi_heads, image_size) % D is hidden dimension
%% === Define Common Parameters ===
global D n r c heads H layer;
global Power_Opamp Power_multi_Opamp Power_TG Area_Opamp Area_memr Area_TG t T_Opamp T_multi_Opamp;

n = patch_size;                     % Each patch is n-by-n (e.g., 16x16)
r = (image_size/(patch_size^2))+1;  % Number of embedded patch groups (including class token)
c = 3;                              % Number of RGB channels
heads = multi_heads;                % Number of attention heads
H = heads*4*64;                     % Hidden neurons of the MLP
% H = 3072;
D = heads*64;                       % Embedding dimension

if heads == 16
    layer = 24;                     % Number of encoder layers for ViT-L
else
    layer = 12;                     % Number of encoder layers for ViT-Base/Small
end

T_Opamp = 0.14e-9;                  % Op-amp delay (s)

Power_Opamp = 1.5e-4;               % Power of one op-amp (W)
Power_TG = 4.81e-9;                 % Power of one transmission gate (W)

Area_Opamp = 4117;                  % Area of one op-amp (unit: F^2 or normalized unit used in your model)
Area_memr = 16;                     % Area of one memristor cell / crosspoint (same unit convention)
Area_TG = 140;                      % Area of one transmission gate

%% Multiplier op-amp delay/power sweep (commented presets)
% % source current is 1e-6
% Power_multi_Opamp = 3.8e-6;
% T_multi_Opamp = 5.08e-9;
%
% % source current is 2e-6
% Power_multi_Opamp = 7.56e-6;
% T_multi_Opamp = 2.38e-9;
%
% % source current is 3e-6
% Power_multi_Opamp = 11.27e-6;
% T_multi_Opamp = 1.48e-9;
%
% % source current is 4e-6
% Power_multi_Opamp = 14.93e-6;
% T_multi_Opamp = 0.98e-9;

% source current is 5e-6 (selected operating point)
Power_multi_Opamp = 18.52e-6;
T_multi_Opamp = 0.73e-9;
Area_multi_Opamp = 2039;            % Area of one multiplier op-amp using 16nm FinFET (given assumption)

% % source current is 6e-6
% Power_multi_Opamp = 22.05e-6;
% T_multi_Opamp = 0.7e-9;

A_analog_patch = zeros(12,11);      % add, sub, mul, sqrt, div, scale/offset, register, VMM_memr, VMM_mul, exp, total
E_analog_patch = zeros(12, 11);
T_analog_patch = zeros(12, 11);

%% Step 1: Layer Normalization
[~, T_add11, A_add11] = adder(r);
[~, T_add12, A_add12] = adder(r);
A_analog_patch(1,1) = A_add11 + A_add12;
T_analog_patch(1,1) = T_add11 + T_add12;

[~, T_analog_patch(1,2), A_analog_patch(1,2)] = subtractor(r*D);
[~, T_analog_patch(1,3), A_analog_patch(1,3)] = multiplier(r*D);
[~, T_analog_patch(1,4), A_analog_patch(1,4)] = square_root(r);
[~, T_analog_patch(1,5), A_analog_patch(1,5)] = divider(r*D);
[~, T_analog_patch(1,6), A_analog_patch(1,6)] = scaling_offset(r*D);

A_analog_patch(1, 11) = sum(A_analog_patch(1, 1:10)); % Step 1 total area
A_analog_patch(1, 1:11) = A_analog_patch(1, 1:11)/(10^8);
T_analog_patch(1, 11) = sum(T_analog_patch(1, 1:9));
T_analog_patch(1, 1:11) = T_analog_patch(1, 1:11)*(10^9);

%% Step 2: Register File
[~, ~, A_reg1] = register(r*D+D);
A_analog_patch(12, 11) = A_reg1;    % Register area is accumulated in row 12

%% Step 3: Attention (QK^T / part 2)
[~, T_analog_patch(2,8), A_analog_patch(2,8)] = VMM_memr(r*heads, D, D/heads);

% Extra accounting: memristor array area contribution
A_memrx3 = memr_array(layer, D, r*D);
A_analog_patch(2, 11) = sum(A_analog_patch(2, 1:10)) + A_memrx3; % Step 3 total area

A_analog_patch(2, 1:11) = A_analog_patch(2, 1:11)/(10^8);
T_analog_patch(2, 11) = sum(T_analog_patch(2, 1:10));
T_analog_patch(2, 1:11) = T_analog_patch(2, 1:11)*(10^9);

%% Step 4: Attention (softmax input / part 1)
[~, T_analog_patch(3,8), A_analog_patch(3,8)] = VMM_memr(heads, D, D);

% Extra accounting: memristor array area contribution
A_memrx4 = memr_array(layer, D, heads*D);
A_analog_patch(3, 11) = sum(A_analog_patch(3, 1:10)) + A_memrx4; % Step 4 total area

A_analog_patch(3, 1:11) = A_analog_patch(3, 1:11)/(10^8);
T_analog_patch(3, 11) = sum(T_analog_patch(3, 1:10));
T_analog_patch(3, 1:11) = T_analog_patch(3, 1:11)*(10^9);

%% Step 5: Analog Multiplication (VMM using multipliers + adders)
[~, T_analog_patch(4,9), A_analog_patch(4,9)] = VMM_multi(heads, D, r);

A_analog_patch(4, 11) = sum(A_analog_patch(4, 1:10)); % Step 5 total area
A_analog_patch(4, 1:11) = A_analog_patch(4, 1:11)/(10^8);
T_analog_patch(4, 11) = sum(T_analog_patch(4, 1:10));
T_analog_patch(4, 1:11) = T_analog_patch(4, 1:11)*(10^9);

%% Step 6: SoftMax
[~, T_analog_patch(5,10), A_analog_patch(5,10)] = exp(r*heads);
[~, T_analog_patch(5,1),  A_analog_patch(5,1)]  = adder(heads);
[~, T_analog_patch(5,5),  A_analog_patch(5,5)]  = divider(r*heads);

A_analog_patch(5, 11) = sum(A_analog_patch(5, 1:10)); % Step 6 total area
A_analog_patch(5, 1:11) = A_analog_patch(5, 1:11)/(10^8);
T_analog_patch(5, 11) = sum(T_analog_patch(5, 1:10));
T_analog_patch(5, 1:11) = T_analog_patch(5, 1:11)*(10^9);

%% Step 7: Register File
[~, ~, A_reg2] = register(r*D+r*heads+D);
A_analog_patch(12, 11) = A_analog_patch(12, 11) + A_reg2; % Accumulate register area

%% Step 8: Analog Multiplication (VMM using multipliers + adders)
[~, T_analog_patch(6,9), A_analog_patch(6,9)] = VMM_multi(heads, r, D/heads);

A_analog_patch(6, 11) = sum(A_analog_patch(6, 1:10)); % Step 8 total area
A_analog_patch(6, 1:11) = A_analog_patch(6, 1:11)/(10^8);
T_analog_patch(6, 11) = sum(T_analog_patch(6, 1:10));
T_analog_patch(6, 1:11) = T_analog_patch(6, 1:11)*(10^9);

%% Step 9: Linear Projection
[~, T_analog_patch(7,8), A_analog_patch(7,8)] = VMM_memr(1, D, D);

% Extra accounting: memristor array area contribution
A_memrx9 = memr_array(layer, D, D);
A_analog_patch(7, 11) = sum(A_analog_patch(7, 1:10)) + A_memrx9; % Step 9 total area

A_analog_patch(7, 1:11) = A_analog_patch(7, 1:11)/(10^8);
T_analog_patch(7, 11) = sum(T_analog_patch(7, 1:10));
T_analog_patch(7, 1:11) = T_analog_patch(7, 1:11)*(10^9);

%% Step 10: Residual Addition
[~, T_analog_patch(8,1), A_analog_patch(8,1)] = adder(D);

A_analog_patch(8, 11) = sum(A_analog_patch(8, 1:10)); % Step 10 total area
A_analog_patch(8, 1:11) = A_analog_patch(8, 1:11)/(10^8);
T_analog_patch(8, 11) = sum(T_analog_patch(8, 1:10));
T_analog_patch(8, 1:11) = T_analog_patch(8, 1:11)*(10^9);

%% Step 11: Register File
[~, ~, A_reg3] = register(D);
A_analog_patch(12, 11) = A_analog_patch(12, 11) + A_reg3; % Accumulate register area

%% Step 12: Layer Normalization
[~, T_add121, A_add121] = adder(1);
[~, T_add122, A_add122] = adder(1);
A_analog_patch(9,1) = A_add121 + A_add122;
T_analog_patch(9,1) = T_add121 + T_add122;

[~, T_analog_patch(9,2), A_analog_patch(9,2)] = subtractor(D);
[~, T_analog_patch(9,3), A_analog_patch(9,3)] = multiplier_step9(D); % Step 9 is the critical path; use faster op-amp model here
[~, T_analog_patch(9,4), A_analog_patch(9,4)] = square_root(1);
[~, T_analog_patch(9,5), A_analog_patch(9,5)] = divider(D);
[~, T_analog_patch(9,6), A_analog_patch(9,6)] = scaling_offset(D);

A_analog_patch(9, 11) = sum(A_analog_patch(9, 1:10)); % Step 12 total area
A_analog_patch(9, 1:11) = A_analog_patch(9, 1:11)/(10^8);
T_analog_patch(9, 11) = sum(T_analog_patch(9, 1:9));
T_analog_patch(9, 1:11) = T_analog_patch(9, 1:11)*(10^9);

%% Step 13: Register File
[~, ~, A_reg4] = register(D+D);
A_analog_patch(12, 11) = A_analog_patch(12, 11) + A_reg4; % Accumulate register area

%% Step 14: MLP
[~, Delay141_total, Area141_total] = VMM_memr(1, D, H);
[~, Delay142_total, Area142_total] = VMM_memr(1, H, D);
A_analog_patch(10, 8) = Area141_total + Area142_total;
T_analog_patch(10, 8) = Delay141_total + Delay142_total;

% Extra accounting: memristor array area contribution (two crossbars)
A_memrx141 = memr_array(layer, D, H);
A_memrx142 = memr_array(layer, D, H);
A_analog_patch(10, 11) = sum(A_analog_patch(10, 1:10)) + A_memrx141 + A_memrx142; % Step 14 total area

A_analog_patch(10, 1:11) = A_analog_patch(10, 1:11)/(10^8);
T_analog_patch(10, 11) = sum(T_analog_patch(10, 1:10));
T_analog_patch(10, 1:11) = T_analog_patch(10, 1:11)*(10^9);

%% Step 15: Residual Addition
[~, T_analog_patch(11,1), A_analog_patch(11,1)] = adder(D);

A_analog_patch(11, 11) = sum(A_analog_patch(11, 1:10)); % Step 15 total area
A_analog_patch(11, 1:11) = A_analog_patch(11, 1:11)/(10^8);
T_analog_patch(11, 11) = sum(T_analog_patch(11, 1:10));
T_analog_patch(11, 1:11) = T_analog_patch(11, 1:11)*(10^9);

%% Step 16: Register File
[~, T_analog_patch(12, 7), A_reg5] = register(D);
A_analog_patch(12, 11) = A_analog_patch(12, 11) + A_reg5; % Accumulate register area
A_analog_patch(12, 1:11) = A_analog_patch(12, 1:11)/(10^8);
T_analog_patch(12, 11) = sum(T_analog_patch(12, 1:10));
T_analog_patch(12, 1:11) = T_analog_patch(12, 1:11)*(10^9);

%% Max Stage Delay Calculation (pipeline clock period)
t_stage = zeros(5,1);               % Store the maximum delay per pipeline stage

t_stage(1) = sum(T_analog_patch([1,12], 11));        % Stage 1
t_stage(2) = sum(T_analog_patch([3,4,5,12], 11));    % Stage 2
t_stage(3) = sum(T_analog_patch([6,7,8,12], 11));    % Stage 3
t_stage(4) = sum(T_analog_patch([9,12], 11));        % Stage 4
t_stage(5) = sum(T_analog_patch([10,11,12], 11));    % Stage 5

% Use the maximum stage delay as the new clock cycle
t = max(t_stage) * (10^(-9));       % Clock cycle (s)

%% Per-step energy evaluation
% Step 1
[E_add11, ~, ~] = adder(r);
[E_add12, ~, ~] = adder(r);
E_analog_patch(1,1) = E_add11 + E_add12;
[E_analog_patch(1,2), ~, ~] = subtractor(r*D);
[E_analog_patch(1,3), ~, ~] = multiplier(r*D);
[E_analog_patch(1,4), ~, ~] = square_root(r);
[E_analog_patch(1,5), ~, ~] = divider(r*D);
[E_analog_patch(1,6), ~, ~] = scaling_offset(r*D);

E_analog_patch(1, 11) = sum(E_analog_patch(1, 1:10));
E_analog_patch(1, 1:11) = E_analog_patch(1, 1:11)*(10^9);

% Step 2 (registers)
[E_analog_patch(12,7), ~, ~] = register(r*D+r*D);
E_analog_patch(12, 11) = sum(E_analog_patch(12, 1:10));

% Step 3
[E_analog_patch(2,8), ~, ~] = VMM_memr(r*heads, D, D/heads);
E_analog_patch(2, 11) = sum(E_analog_patch(2, 1:10));
E_analog_patch(2, 1:11) = E_analog_patch(2, 1:11)*(10^9);

% Step 4
[E_analog_patch(3,8),  ~, ~] = VMM_memr(heads, D, D);
E_analog_patch(3, 11) = sum(E_analog_patch(3, 1:10));
E_analog_patch(3, 1:11) = E_analog_patch(3, 1:11)*(10^9);

% Step 5
[E_analog_patch(4,9),  ~, ~] = VMM_multi(heads, D, r);
E_analog_patch(4, 11) = sum(E_analog_patch(4, 1:10));
E_analog_patch(4, 1:11) = E_analog_patch(4, 1:11)*(10^9);

% Step 6
[E_analog_patch(5,10), ~, ~] = exp(r*heads);
[E_analog_patch(5,1),  ~, ~] = adder(heads);
[E_analog_patch(5,5),  ~, ~] = divider(r*heads);
E_analog_patch(5, 11) = sum(E_analog_patch(5, 1:10));
E_analog_patch(5, 1:11) = E_analog_patch(5, 1:11)*(10^9);

% Step 7 (registers)
[E_reg2,  ~, ~] = register(r*D+r*heads+D);
E_analog_patch(12, 11) = E_analog_patch(12, 11) + E_reg2;

% Step 8
[E_analog_patch(6,9),  ~, ~] = VMM_multi(heads, r, D/heads);
E_analog_patch(6, 11) = sum(E_analog_patch(6, 1:10));
E_analog_patch(6, 1:11) = E_analog_patch(6, 1:11)*(10^9);

% Step 9
[E_analog_patch(7,8),  ~, ~] = VMM_memr(1, D, D);
E_analog_patch(7, 11) = sum(E_analog_patch(7, 1:10));
E_analog_patch(7, 1:11) = E_analog_patch(7, 1:11)*(10^9);

% Step 10
[E_analog_patch(8,1),  ~, ~] = adder(D);
E_analog_patch(8, 11) = sum(E_analog_patch(8, 1:10));
E_analog_patch(8, 1:11) = E_analog_patch(8, 1:11)*(10^9);

% Step 11 (registers)
[E_reg3,  ~, ~] = register(D);
E_analog_patch(12, 11) = E_analog_patch(12, 11) + E_reg3;

% Step 12
[E_add121, ~, ~] = adder(1);
[E_add122, ~, ~] = adder(1);
E_analog_patch(9,1) = E_add121 + E_add122;
[E_analog_patch(9,2), ~, ~] = subtractor(D);
[E_analog_patch(9,3), ~, ~] = multiplier(D);
[E_analog_patch(9,4), ~, ~] = square_root(1);
[E_analog_patch(9,5), ~, ~] = divider(D);
[E_analog_patch(9,6), ~, ~] = scaling_offset(D);
E_analog_patch(9, 11) = sum(E_analog_patch(9, 1:10));
E_analog_patch(9, 1:11) = E_analog_patch(9, 1:11)*(10^9);

% Step 13 (registers)
[E_reg4, ~, ~] = register(D+D);
E_analog_patch(12, 11) = E_analog_patch(12, 11) + E_reg4;

% Step 14
[Energy141_total, ~, ~] = VMM_memr(1, D, H);
[Energy142_total, ~, ~] = VMM_memr(1, H, D);
E_analog_patch(10, 8) = Energy141_total + Energy142_total;
E_analog_patch(10, 11) = sum(E_analog_patch(10, 1:10));
E_analog_patch(10, 1:11) = E_analog_patch(10, 1:11)*(10^9);

% Step 15
[E_analog_patch(11,1), ~, ~] = adder(D);
E_analog_patch(11, 11) = sum(E_analog_patch(11, 1:10));
E_analog_patch(11, 1:11) = E_analog_patch(11, 1:11)*(10^9);

% Step 16 (registers)
[E_reg5, ~, ~] = register(D);
E_analog_patch(12, 11) = E_analog_patch(12, 11) + E_reg5;
E_analog_patch(12, 1:11) = E_analog_patch(12, 1:11)*(10^9);

%% Aggregate area/delay/energy for the analog design
A_analog_patch(13,1:11) = sum(A_analog_patch(1:12, :), 1);
E_analog_patch(13,1:11) = sum(E_analog_patch(1:12, :), 1); % Total energy
T_analog_patch(13,1:11) = sum(T_analog_patch(1:12, :), 1); % Total delay

T_analog_patch(13,11) = max(t_stage) * r;                  % Pipeline-limited latency scaled by r
E_analog_patch(13,11) = E_analog_patch(1,11) + sum(E_analog_patch(2:12,11)) * r;

% Scale per-step totals by r for steps 2..12
E_analog_patch(2:12, 11) = E_analog_patch(2:12, 11) * r;
T_analog_patch(2:12, 11) = T_analog_patch(2:12, 11) * r;

A_analog_patch(13, 11) = A_analog_patch(13, 11) * 22.5 * (10^(-3)); % Total area (mm^2) - comment out for bar plot
T_analog_patch(13, 11) = T_analog_patch(13, 11) * layer;           % Total delay (ns) - comment out for bar plot
E_analog_patch(13, 11) = E_analog_patch(13, 11) * (1e-3) * layer;  % Total energy (uJ) - comment out for bar plot

A_total = A_analog_patch(1:13, 11);
E_total = E_analog_patch(1:13, 11);
T_total = T_analog_patch(1:13, 11);

%% Common module models

function [E, T, A] = register(N)  % N registers
A = N*(2*Area_Opamp + 2*Area_TG);
E = N*(2*Power_Opamp + 2*Power_TG)*t;
T = 2*T_Opamp;
end

function [E, T, A] = adder(N)      % N adders
A = N*Area_Opamp;
E = N*Power_Opamp*t;
T = T_Opamp;
end

function [E, T, A] = multiplier(N) % N multipliers
A = N*4*Area_multi_Opamp;
E = N*4*Power_multi_Opamp*t;
T = 3*T_multi_Opamp;
end

function [E, T, A] = multiplier_step9(N) % Step 9 has the critical path; use faster op-amp assumption to reduce delay
A = N*4*Area_Opamp;
E = N*4*Power_Opamp*t;
T = 3*T_Opamp;
end

function [E, T, A] = subtractor(N) % N subtractors
A = N*Area_Opamp;
E = N*Power_Opamp*t;
T = T_Opamp;
end

function [E, T, A] = square_root(N) % N square-root circuits
A = N*5*Area_Opamp;
E = N*5*Power_Opamp*t;
T = 5*T_Opamp;
end

function [E, T, A] = divider(N)     % N divider circuits
A = N*5*Area_Opamp;
E = N*5*Power_Opamp*t;
T = 5*T_Opamp;
end

function [E, T, A] = exp(N)         % N exponential circuits
A = N*3*Area_Opamp;
E = N*3*Power_Opamp*t;
T = 3*T_Opamp;
end

function [E, T, A] = scaling_offset(N) % N scaling/offset circuits
A = N*2*Area_Opamp;
E = N*2*Power_Opamp*t;
T = 2*T_Opamp;
end

function [E, T, A] = VMM_memr(N, row, col) % N VMM blocks using memristor crossbars + op-amps; each crossbar is row-by-col
E = (row+col)*Power_Opamp*t*N;
A = (row+col)*Area_Opamp*N + 2*col*row*N*Area_memr;
[T_crossbar] = crossbar_interconnect_delay(col, 2*row);
T = T_crossbar;
end

function [E, T, A] = VMM_multi(N, row, col) % N VMM blocks using analog multipliers + adders; equivalent row-by-col mapping
[E_func_multi, T_func_multi, A_func_multi] = multiplier(N*row*col);
[E_func_add,  T_func_add,  A_func_add]  = adder(N*col);
E = E_func_multi + E_func_add;
A = A_func_multi + A_func_add;
T = T_func_multi + T_func_add;
end

%% Extra: memristor array area accounting
function A = memr_array(N, row, col)
A = 2*col*row*N*Area_memr;
end

function [max_delay] = crossbar_interconnect_delay(width_array, height_array) % height_array corresponds to dual-array (2x rows)
    material = 0;       % Copper interconnect
    width = 30e-9;      % Wire width (m)
    height = 60e-9;     % Wire height (m), aspect ratio AR = 2
    R_memr = 10120;     % Average memristor resistance (ohm), ref: "THOUSAND OF ..." (use mid-point)
    d_memr = 1e-9;      % Memristor functional layer thickness (m)
    A_memr = 9e-16;     % Memristor capacitor area (m^2), ref: 4F^2
    diel_memr = 15;     % Relative permittivity of HfO2/Al2O3 stack
    epsilon = 8.854e-12;% Vacuum permittivity (F/m)
    topamp = 0.14e-9;   % Op-amp delay (s)
    graRcon = 0;        % Graphene contact resistance (unused)
    gralayer = 0;       % Number of graphene layers (unused)
    lmfp = 0;           % Mean free path (unused)

    % Memristor capacitance
    Cap_memr = diel_memr*epsilon*A_memr/d_memr;

    % Longest horizontal wire length
    length_h = width_array * 60e-9;
    [res_h, ~, cap_h] = wire_RC(material, width, height, length_h, graRcon, gralayer, lmfp);

    % Elmore delay estimation for horizontal direction + op-amp delay
    delay_h = 0.7*(0.5*(width_array^2)*res_h*cap_h/(width_array^2) + ...
                   0.25*(width_array)*(width_array-1)*res_h*(Cap_memr/2)/(width_array) + ...
                   0.5*(width_array)*R_memr*Cap_memr/2 + ...
                   (width_array)*R_memr*cap_h/(width_array)) + topamp;

    % Longest vertical wire length
    length_v = height_array * 60e-9;
    [res_v, ~, cap_v] = wire_RC(0, width, height, length_v, graRcon, gralayer, lmfp);

    % Elmore delay estimation for vertical direction + op-amp delay
    delay_v = 0.7*(0.5*(height_array^2)*res_v*cap_v/(height_array^2) + ...
                   0.25*(height_array)*(height_array+1)*res_v*(Cap_memr/2)/(height_array)) + topamp;

    % Total maximum delay
    max_delay = delay_h + delay_v;
end

%% z_interconnect_Rpu_Cpu
% Electrical Engineering, The University of Texas at Arlington (UTA)
% Zhenlin Pei (zhenlin.pei@mavs.uta.edu)
%% Version
% 05/21/2024: Version 1
% - Compute resistance per unit length (RPU) and capacitance per unit length (CPU)
% - Based on interconnect material, width, and height.

function [res,res_cont,cap] = wire_RC(material, width, height, length,graRcon,gralayer,lmfp)
R = 0.5; p_size = 0.5;              % Cu interconnect scattering parameters
lambda = 38e-9;                      % Cu mean free path (MFP)
del_gra = 0.335e-9;                  % Spacing between graphene layers
hvalue = 6.62607004e-34;             % Planck constant
evalue = 1.6e-19;                    % Elementary charge
scalingmfp = 2.03;                   % MFP scaling factor (legacy setting)
rq = 12.9e3;                         % Quantum resistance (ohm)
kcd = 1.43e18;                       % Average channel density (legacy setting)
barrier = 3e-9;                      % Cu barrier thickness (m)

res_cont = 0;

if material == 0  % Cu interconnect
    % NOTE: variables use SI units (m, ohm); for rho reference see the original model documentation
    grain_eff_cfg = 1;               % grain_eff_cfg = 3 for Gra+Cu
    ar = (height-barrier)/(width-2*barrier);
    alpha_scatter = lambda/(grain_eff_cfg*min((width-2*barrier),(height-barrier)))*R/(1-R);
    rho = 1.67e-8*(1/3./(1./3-alpha_scatter./2+alpha_scatter.^2-alpha_scatter.^3*log(1+1/alpha_scatter)) + ...
          .45.*(1-p_size).*(1+ar)./ar*lambda./((width-2*barrier)));

    rpu = rho /(ar*(width-2*barrier)*(width-2*barrier));
    res = rpu*length;
    R_qc_gra = 0;
end

% Raphael CPU fitting under ar=0.1:0.1:3 (legacy fit)
ar = height./width;

cpu = ((6.353081e-11)*ar + (1.280564e-10)); % F/m
lpu = (3.865760e-09)*ar^4 + (-3.114106e-08)*ar^3 + (9.755482e-08)*ar^2 + (-1.688940e-07)*ar + (3.191250e-07);
cm  = (3.079641e-11)*ar + (8.040714e-12);
epsilon = 8.854e-12;                 % F/m
diel = 3.5;
d = width;
cmo = diel*epsilon*width^2/2.8e-8;    % Assumed clock wire spacing (legacy assumption)
lm  = (-4.316812e-10)*ar^4 + (4.067811e-09)*ar^3 + (-1.605066e-08)*ar^2 + (3.571274e-08)*ar + (2.409236e-08);

cap = cpu*length;
Cwire = cap;
end
end