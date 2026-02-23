function [A_total, E_total, T_total, A_digit, E_digit, T_digit] = digital_5nm_version(patch_size, multi_heads, image_size) % D is hidden dimension
%% === Define Common Parameters ===
global D n r c heads H nbit layer tech_node;
global Vdd;
Vdd = 0.7;
n = patch_size; % patch size: n x n
r = (image_size/(patch_size^2))+1; % number of embedded patches (+1 for class token)
c = 3; % number of RGB channels
heads = multi_heads; % number of attention heads
H = heads*4*64; % hidden neurons in MLP
% H = 3072;
D = heads*64;
tech_node = 5; % 5 nm technology node

if heads == 16
    layer = 24; % encoder layers: 12, 24, ...
else
    layer = 12;
end

% CMOS parameters
nbit = 8;

global A_HA A_FA E_HA E_FA T_FA T_HA;
% Adder parameters
A_FA = 30624;
A_HA = 15312;

T_FA = 31.2*(1e-12);
T_HA = 15.6*(1e-12);

E_FA = 6.11*(1e-15); % J
E_HA = 3.05*(1e-15); % J

global tram Eram Aram;
% RAM per-bit parameters
tram=6.24*1e-12;
Eram=0.568*1e-15;
Aram=3168; % F^2 per bit
Nread = 768; % One read fetches 768*8 bits = 768 bytes.
Bandwidth = 3.35e12; % Nvidia GPU H100 memory bandwidth
Tclk = Nread/Bandwidth; % time of one read cycle

global A_HS A_FS E_HS E_FS T_FS T_HS A_MUX A_INV T_MUX T_INV E_INV E_MUX;
A_FS = 33792;
A_HS = 16896;
A_MUX = 15312;
A_INV = 1584;

T_FS = 34.32*1e-12;
T_HS = 17.16*1e-12;
T_MUX = 20.28*1e-12;
T_INV = 3.12*1e-12;

E_FS = 6.674*1e-15; % J
E_HS = 3.337*1e-15; % J
E_INV = 0.284*1e-15; % J
E_MUX = 2.982*1e-15; % J

%% TODO: remove hard-coded numbers below and use variables above to make the code generic

A_digit = zeros(12,8); % add, div, nbit_subtractor, mult, sram, LUT, square root, total
E_digit = zeros(12, 8);
T_digit = zeros(12, 8);

%% Compute number of pipeline stages needed for steps 3/4/9/14
[~, T_multi, ~] = multiplier(Nread, nbit);  % multiply nbit-binary, with N such multipliers
[~, T_add, ~] = adder(1, Nread, nbit);      % for each adder: sum N nbit-binary numbers, with r such adders
Num = floor((T_multi+T_add)/Tclk)+1;

%% Step 1
[E_add11, T_add11, A_add11] = adder(r, D, nbit);

[E_div11, T_div11, A_div11] = divider(r*D/2, 2*nbit); % Reuse the divider in step 6, assuming step 6 has r*D/2 dividers.
if r < (r*D/2)
    T_div11 = T_div11;
else
    % Compute the integer part and increment it by 1
    factor = floor((r) / (r*D/2)) + 1;

    % Update T_div11
    T_div11 = factor * T_div11;
end
E_div11 = E_div11*r/(r*D/2);

[E_digit(1,3), T_digit(1,3), A_digit(1,3)] = nbit_subtractor(r*D, nbit);
[E_multi11, T_multi11, A_multi11] = multiplier(r*D, nbit);
[E_add12, T_add12, A_add12] = adder(r, D, nbit);

[E_div12, T_div12, A_div12] = divider(r*D/2, 2*nbit); % Reuse the divider in step 6, assuming step 6 has r*D/2 dividers.
if r < (r*D/2)
    T_div12 = T_div12;
else
    % Compute the integer part and increment it by 1
    factor = floor((r) / (r*D/2)) + 1;

    % Update T_div12
    T_div12 = factor * T_div12;
end
E_div12 = E_div12*r/(r*D/2);

[E_digit(1,7), T_digit(1,7), A_digit(1,7)] = square_root(r, nbit);

[E_div13, T_div13, A_div13] = divider(r*D/2, 2*nbit); % Reuse the 2n-bit divider in step 6, assuming step 6 has r*D/2 dividers.
if r*D < (r*D/2)
    T_div13 = T_div13;
else
    % Compute the integer part and increment it by 1
    factor = floor((r*D) / (r*D/2)) + 1;

    % Update T_div13
    T_div13 = factor * T_div13;
end
E_div13 = E_div13*r*D/(r*D/2);

[E_multi12, T_multi12, A_multi12] = multiplier(r*D, nbit);
[E_add13, T_add13, A_add13] = adder(r*D, 2, nbit);
A_digit(1,1) = max([A_add11, A_add12, A_add13])/(10^8);
A_digit(1,2) = max([A_div11, A_div12, A_div13])/(10^8);
A_digit(1,3) = A_digit(1,3)/(10^8);
A_digit(1,4) = max([A_multi11, A_multi12])/(10^8);
A_digit(1,7) = A_digit(1,7)/(10^8);
T_digit(1,1) = (T_add11+T_add12+T_add13)*(10^9);
T_digit(1,2) = (T_div11+T_div12+T_div13)*(10^9);
T_digit(1,3) = T_digit(1,3)*(10^9);
T_digit(1,4) = (T_multi11+T_multi12)*(10^9);
T_digit(1,7) = T_digit(1,7)*(10^9);
E_digit(1,1) = (E_add11+E_add12+E_add13)*(10^9);
E_digit(1,2) = (E_div11+E_div12+E_div13)*(10^9);
E_digit(1,3) = E_digit(1,3)*(10^9);
E_digit(1,4) = (E_multi11+E_multi12)*(10^9);
E_digit(1,7) = E_digit(1,7)*(10^9);
A_digit(1, 8) = sum(A_digit(1, 1:7)); % step 1 total area
T_digit(1, 8) = sum(T_digit(1, 1:7));
E_digit(1, 8) = sum(E_digit(1, 1:7));

%% Step 3
[E_digit(2,4), T_digit(2,4), A_digit(2,4)] = multiplier(r*Nread*Num, nbit);
[E_digit(2,1), T_digit(2,1), A_digit(2,1)] = adder(r*Num, Nread, nbit);
Area3_digit = (A_digit(2,1) + A_digit(2,4))*((tech_node)^2)*(1e-18);
[E_digit(2,5), T_digit(2,5), A_digit(2,5)] = sram(1, D*D, nbit, Nread, Tclk, Area3_digit, layer);
A_digit(2,8) = sum(A_digit(2, 1:7));
A_digit(2,1:8) = A_digit(2,1:8)/(10^8);
T_digit(2,4) = T_digit(2,4);
T_digit(2,1) = T_digit(2,1);
E_digit(2,4) = E_digit(2,4)*D*D/(Num*Nread);
E_digit(2,1) = E_digit(2,1)*D*D/(Num*Nread);
T_digit(2,8) = (sum(T_digit(2, 1:7)));
T_digit(2,1:8) = T_digit(2,1:8)*(10^9);
E_digit(2,8) = (sum(E_digit(2, 1:7)));
E_digit(2,1:8) = E_digit(2,1:8)*(10^9);

%% Step 4
[E_digit(3,4), T_digit(3,4), A_digit(3,4)] = multiplier(r*Nread*Num, nbit);
[E_digit(3,1), T_digit(3,1), A_digit(3,1)] = adder(r*Num, Nread, nbit);
Area4_digit = (A_digit(3,4) + A_digit(3,1))*((tech_node)^2)*(1e-18);
[E_digit(3,5), T_digit(3,5), A_digit(3,5)] = sram(1, D*D*heads, nbit, Nread, Tclk, Area4_digit, layer);
A_digit(3,8) = sum(A_digit(3, 1:7));
A_digit(3,1:8) = A_digit(3,1:8)/(10^8);
T_digit(3,4) = T_digit(3,4);
T_digit(3,1) = T_digit(3,1);
E_digit(3,4) = E_digit(3,4)*D*D*heads/(Nread*Num);
E_digit(3,1) = E_digit(3,1)*D*D*heads/(Nread*Num);
T_digit(3,8) = sum(T_digit(3, 1:7));
T_digit(3,1:8) = T_digit(3,1:8)*(10^9);
E_digit(3,8) = sum(E_digit(3, 1:7));
E_digit(3,1:8) = E_digit(3,1:8)*(10^9);

%% Step 5
[E_digit(4,4), T_digit(4,4), A_digit(4,4)] = multiplier(r*Nread*Num, nbit);
[E_digit(4,1), T_digit(4,1), A_digit(4,1)] = adder(r*Num, Nread, nbit); % Separate step 5 into r stages to reduce area

if (r*D*r*heads) < (r * Nread * Num)
    % Keep T_digit(4,4) unchanged
    T_digit(4,4) = T_digit(4,4);
else
    % Compute the integer part and increment it by 1
    factor = floor((r*D*r*heads) / (r * Nread * Num)) + 1;

    % Update T_digit(4,4)
    T_digit(4,4) = factor * T_digit(4,4);
end

E_digit(4,4) = E_digit(4,4)*(r*D*r*heads/(r*Nread*Num));

if (r*D*r*heads) < (r * Nread * Num)
    % Keep T_digit(4,1) unchanged
    T_digit(4,1) = T_digit(4,1);
else
    % Compute the integer part and increment it by 1
    factor = floor((r*D*r*heads) / (r * Nread * Num)) + 1;

    % Update T_digit(4,1)
    T_digit(4,1) = factor * T_digit(4,1);
end

E_digit(4,1) = E_digit(4,1)*(r*D*r*heads/(r*Nread*Num));
A_digit(4,8) = sum(A_digit(4, 1:7));
A_digit(4,1:8) = A_digit(4,1:8)/(10^8);
T_digit(4,8) = sum(T_digit(4, 1:7));
T_digit(4,1:8) = T_digit(4,1:8)*(10^9);
E_digit(4,8) = sum(E_digit(4, 1:7));
E_digit(4,1:8) = E_digit(4,1:8)*(10^9);

%% Step 6
[E_digit(5,1), T_digit(5,1), A_digit(5,1)] = adder(r*Num/2, Nread, 2*nbit);
if (r * r * heads) < (r * Nread * Num / 2)
    % Keep T_digit(5,1) unchanged
    T_digit(5,1) = T_digit(5,1);
else
    % Compute the integer part and increment it by 1
    factor = floor((r * r * heads) / (r * Nread * Num / 2)) + 1;

    % Update T_digit(5,1)
    T_digit(5,1) = factor * T_digit(5,1);
end

E_digit(5,1) = E_digit(5,1)*(r*r*heads/(r*Nread*Num/2));
[E_digit(5,2), T_digit(5,2), A_digit(5,2)] = divider(r*D/2, 2*nbit); % 2n-bit divider

if (r * r * heads) < (r*D/2)
    % Keep T_digit(5,2) unchanged
    T_digit(5,2) = T_digit(5,2);
else
    % Compute the integer part and increment it by 1
    factor = floor((r * r * heads) / (r*D/2)) + 1;

    % Update T_digit(5,2)
    T_digit(5,2) = factor * T_digit(5,2);
end
Area6_digit = (A_digit(5,1) + A_digit(5,2))*((tech_node)^2)*(1e-18);
[E_digit(5,6), T_digit(5,6), A_digit(5,6)] = sram(1, r*r*heads, 2*nbit, Nread/2, Tclk, Area6_digit, layer);
A_digit(5,8) = sum(A_digit(5, 1:7));
A_digit(5,1:8) = A_digit(5,1:8)/(10^8);
T_digit(5,8) = sum(T_digit(5, 1:7));
T_digit(5,1:8) = T_digit(5,1:8)*(10^9);
E_digit(5,2) = E_digit(5,2)*r*r*heads/(r*D/2);
E_digit(5,8) = sum(E_digit(5, 1:7));
E_digit(5,1:8) = E_digit(5,1:8)*(10^9);

%% Step 8
[E_digit(6,4), T_digit(6,4), A_digit(6,4)] = multiplier(r*Nread*Num, nbit);
[E_digit(6,1), T_digit(6,1), A_digit(6,1)] = adder(r*Num, Nread, nbit);

A_digit(6,8) = sum(A_digit(6, 1:7));
A_digit(6,1:8) = A_digit(6,1:8)/(10^8);

if (r * D * r) < (r * Nread * Num)
    % Keep T_digit(6,4) unchanged
    T_digit(6,4) = T_digit(6,4);
else
    % Compute the integer part and increment it by 1
    factor = floor((r * D * r) / (r * Nread * Num)) + 1;

    % Update T_digit(6,4)
    T_digit(6,4) = factor * T_digit(6,4);
end

if (r * D * r) < (r * Nread * Num)
    % Keep T_digit(6,1) unchanged
    T_digit(6,1) = T_digit(6,1);
else
    % Compute the integer part and increment it by 1
    factor = floor((r * D * r) / (r * Nread * Num)) + 1;

    % Update T_digit(6,1)
    T_digit(6,1) = factor * T_digit(6,1);
end

E_digit(6,4) = E_digit(6,4)*(r*D*r/(r*Nread*Num));
E_digit(6,1) = E_digit(6,1)*(r*D*r/(r*Nread*Num));
T_digit(6,8) = sum(T_digit(6, 1:7));
T_digit(6,1:8) = T_digit(6,1:8)*(10^9);
E_digit(6,8) = sum(E_digit(6, 1:7));
E_digit(6,1:8) = E_digit(6,1:8)*(10^9);

%% Step 9
[E_digit(7,4), T_digit(7,4), A_digit(7,4)] = multiplier(r*Nread*Num, nbit);
[E_digit(7,1), T_digit(7,1), A_digit(7,1)] = adder(r*Num, Nread, nbit);

Area9_digit = (A_digit(7,4) + A_digit(7,1))*((tech_node)^2)*(1e-18);
[E_digit(7,5), T_digit(7,5), A_digit(7,5)] = sram(1, D*D, nbit, Nread, Tclk, Area9_digit, layer);

A_digit(7,8) = sum(A_digit(7, 1:7));
A_digit(7,1:8) = A_digit(7,1:8)/(10^8);
T_digit(7,4) = T_digit(7,4);
T_digit(7,1) = T_digit(7,1);
E_digit(7,4) = E_digit(7,4)*D*D/(Nread*Num);
E_digit(7,1) = E_digit(7,1)*D*D/(Nread*Num);
T_digit(7,8) = sum(T_digit(7, 1:7));
T_digit(7,1:8) = T_digit(7,1:8)*(10^9);
E_digit(7,8) = sum(E_digit(7, 1:7));
E_digit(7,1:8) = E_digit(7,1:8)*(10^9);

%% Step 10
[E_digit(8,1), T_digit(8,1), A_digit(8,1)] = adder(r*D, 2, nbit);
A_digit(8,8) = sum(A_digit(8, 1:7));
A_digit(8,1:8) = A_digit(8,1:8)/(10^8);
T_digit(8,8) = sum(T_digit(8, 1:7));
T_digit(8,1:8) = T_digit(8,1:8)*(10^9);
E_digit(8,8) = sum(E_digit(8, 1:7));
E_digit(8,1:8) = E_digit(8,1:8)*(10^9);

%% Step 12
[E_add11, T_add11, A_add11] = adder(r, D, nbit);

[E_div11, T_div11, A_div11] = divider(r*D/2, 2*nbit); % Reuse the divider in step 6, assuming step 6 has r*D/2 dividers.
if r < (r*D/2)
    T_div11 = T_div11;
else
    % Compute the integer part and increment it by 1
    factor = floor((r) / (r*D/2)) + 1;

    % Update T_div11
    T_div11 = factor * T_div11;
end
E_div11 = E_div11*r/(r*D/2);

[E_digit(9,3), T_digit(9,3), A_digit(9,3)] = nbit_subtractor(r*D, nbit);
[E_multi11, T_multi11, A_multi11] = multiplier(r*D, nbit);
[E_add12, T_add12, A_add12] = adder(r, D, nbit);

[E_div12, T_div12, A_div12] = divider(r*D/2, 2*nbit); % Reuse the divider in step 6, assuming step 6 has r*D/2 dividers.
if r < (r*D/2)
    T_div12 = T_div12;
else
    % Compute the integer part and increment it by 1
    factor = floor((r) / (r*D/2)) + 1;

    % Update T_div12
    T_div12 = factor * T_div12;
end
E_div12 = E_div12*r/(r*D/2);

[E_digit(9,7), T_digit(9,7), A_digit(9,7)] = square_root(r, nbit);

[E_div13, T_div13, A_div13] = divider(r*D/2, 2*nbit); % Reuse the 2n-bit divider in step 6, assuming step 6 has r*D/2 dividers.
if r*D < (r*D/2)
    T_div13 = T_div13;
else
    % Compute the integer part and increment it by 1
    factor = floor((r*D) / (r*D/2)) + 1;

    % Update T_div13
    T_div13 = factor * T_div13;
end
E_div13 = E_div13*r*D/(r*D/2);

[E_multi12, T_multi12, A_multi12] = multiplier(r*D, nbit);
[E_add13, T_add13, A_add13] = adder(r*D, 2, nbit);
A_digit(9,1) = max([A_add11, A_add12, A_add13])/(10^8);
A_digit(9,2) = max([A_div11, A_div12, A_div13])/(10^8);
A_digit(9,3) = A_digit(1,3)/(10^8);
A_digit(9,4) = max([A_multi11, A_multi12])/(10^8);
A_digit(9,7) = A_digit(1,7)/(10^8);
T_digit(9,1) = (T_add11+T_add12+T_add13)*(10^9);
T_digit(9,2) = (T_div11+T_div12+T_div13)*(10^9);
T_digit(9,3) = T_digit(1,3)*(10^9);
T_digit(9,4) = (T_multi11+T_multi12)*(10^9);
T_digit(9,7) = T_digit(1,7)*(10^9);
E_digit(9,1) = (E_add11+E_add12+E_add13)*(10^9);
E_digit(9,2) = (E_div11+E_div12+E_div13)*(10^9);
E_digit(9,3) = E_digit(1,3)*(10^9);
E_digit(9,4) = (E_multi11+E_multi12)*(10^9);
E_digit(9,7) = E_digit(1,7)*(10^9);
A_digit(9, 8) = sum(A_digit(1, 1:7)); % step 1 total area
T_digit(9, 8) = sum(T_digit(1, 1:7));
E_digit(9, 8) = sum(E_digit(1, 1:7));

%% Step 14
[E_multi141, T_multi141, A_multi141] = multiplier(r*Nread*Num, nbit);
[E_multi142, T_multi142, A_multi142] = multiplier(r*Nread*Num, nbit); % In the pipeline, 5 multiplier sets can be reused cyclically
[E_add141, T_add141, A_add141] = adder(r*Num, Nread, nbit);
[E_add142, T_add142, A_add142] = adder(r*Num, Nread, nbit);
Area141_digit = (A_multi141 + A_add141)*((tech_node)^2)*(1e-18);
Area142_digit = (A_multi142 + A_add142)*((tech_node)^2)*(1e-18);
A_digit(10,4) = max([A_multi141, A_multi142]);
A_digit(10,1) = max([A_add141, A_add142]);

% In step 14, pipeline access time is 0.23 ns, multiply time is 0.14 ns, and add time is 1 ns.
% Hence, within 1 ns we can finish 1 ns / 0.23 ns = 5, plus 1 => 6 sets of data accesses.
% By reusing the adder, we can have heads/5 = 2 sets of this pipeline.
% Finally, the delay is T_access + (T_multiplier + T_add) * 3 for 11 sets of Nread data.
[E_sram141, T_sram141, A_sram141] = sram(1, D*H, nbit, Nread, Tclk, Area141_digit, layer);
[E_sram142, T_sram142, A_sram142] = sram(1, D*H, nbit, Nread, Tclk, Area142_digit, layer);
A_digit(10,5) = A_sram141 + A_sram142;
A_digit(10,8) = sum(A_digit(10, 1:7));
A_digit(10,1:8) = A_digit(10,1:8)/(10^8);
T_digit(10,5) = T_sram141 + T_sram142;
T_digit(10,4) = T_multi141 + T_multi142;
T_digit(10,1) = T_add141 + T_add142;
E_multi141 = E_multi141*(H*D)/(Nread*Num);
E_add141 = E_add141*(H*D)/(Nread*Num);
E_multi142 = E_multi142*(H*D)/(Nread*Num);
E_add142 = E_add142*(H*D)/(Nread*Num);
E_digit(10,5) = E_sram141 + E_sram142;
E_digit(10,4) = E_multi141 + E_multi142;
E_digit(10,1) = E_add141 + E_add142;
T_digit(10,8) = T_digit(10,4)  + T_digit(10,5) + T_digit(10,1);
E_digit(10,8) = sum(E_digit(10, 1:7));
T_digit(10,1:8) = T_digit(10,1:8)*(10^9);
E_digit(10,1:8) = E_digit(10,1:8)*(10^9);

%% Print Results for Step 15
[E_digit(11,1), T_digit(11,1), A_digit(11,1)] = adder(r*D, 2, nbit);
A_digit(11,8) = sum(A_digit(11, 1:7));
A_digit(11,1:8) = A_digit(11,1:8)/(10^8);
T_digit(11,8) = sum(T_digit(11, 1:7));
E_digit(11,8) = sum(E_digit(11, 1:7));
T_digit(11,1:8) = T_digit(11,1:8)*(10^9);
E_digit(11,1:8) = E_digit(11,1:8)*(10^9);

%% Totals
E_digit(13,1:8) = sum(E_digit(1:12, :), 1); % total energy
T_digit(13,1:8) = sum(T_digit(1:12, :), 1); % total delay
A_digit(13, 1) = max(A_digit([1:4, 6:12], 1)) + A_digit(5, 1); % max adder area across steps (reused)
A_digit(13, 2) = max(A_digit(:, 2)); % max divider area across steps (step 6 reused)
A_digit(13, 4) = max(A_digit(:, 4)); % max multiplier area across steps (reused)
A_digit(13, [3, 5:7]) = sum(A_digit(:, [3, 5:7]), 1); % sum remaining blocks across all steps
A_digit(13,8) = sum(A_digit(13, :), 2); % total area

A_digit(13, 8) = A_digit(13, 8)*((tech_node)^2)*(1e-4); % total area (mm^2) - comment this line when plotting bar charts
T_digit(13, 8) = T_digit(13, 8)*layer;                 % total delay (ns) - comment this line when plotting bar charts
E_digit(13, 8) = E_digit(13, 8)*(1e-3)*layer;          % total energy (uJ) - comment this line when plotting bar charts
A_total = A_digit(1:13, 8);
E_total = E_digit(1:13, 8);
T_total = T_digit(1:13, 8);

%% Common module functions
function [E, T, A] = adder(r, N, nbit)  % For each adder: sum N nbit-binary numbers; r such adders
N_FA = r*(N-1)*(nbit-1); % Adding N numbers requires (N-1) n-bit adders; each needs (nbit-1) 1-bit full adders
N_HA = r*(N-1);          % Each n-bit adder also needs 1 1-bit half adder
A = N_HA*A_HA + N_FA*A_FA;
E = N_HA*E_HA + N_FA*E_FA;
% Assume the adders are arranged in a tree
if log2(N) ~= floor(log2(N)) % Check whether the number of stages is an integer
    T = (floor(log2(N)) + 1) * ((nbit - 1) * T_FA + T_HA);
else
    T = log2(N) * ((nbit - 1) * T_FA + T_HA);
end
end

function [E, T, A] = divider(N, nbit)  % For each: divide nbit-binary; N such dividers
N_FS = N*(nbit^2);
N_HS = N*nbit;
N_MUX = N*(nbit^2);
N_INV = N*nbit;
A = N_HS*A_HS + N_FS*A_FS + N_MUX*A_MUX + N_INV*A_INV;
E = N_HS*E_HS + N_FS*E_FS + N_MUX*E_MUX + N_INV*E_INV;
T = T_HS + T_FS*(nbit + (nbit+2)*(nbit-1)/2) + T_MUX*(nbit-1) + T_INV*nbit; % Use the longest path
end

function [E, T, A] = multiplier(N, nbit)  % Multiply nbit-binary; N such multipliers
N_FA = ((nbit-1)*(nbit-2)+(nbit-2))*N;
N_HA = N*nbit;
A = N_HA*A_HA + N_FA*A_FA;
E = N_HA*E_HA + N_FA*E_FA;
T = T_HA*(nbit-1)+T_FA*(nbit-1); % Use the longest path
end

function [E, T, A] = nbit_subtractor(N, nbit)  % Subtract nbit-binary; N such subtractors
N_FS = N*(nbit-1);
N_HS = N;
A = N_HS*A_HS + N_FS*A_FS;
E = N_HS*E_HS + N_FS*E_FS;
T = T_HS + T_FS*(nbit - 1); % Use the longest path
end

function [E, T, A] = square_root(N, nbit)  % Square-root unit for nbit-binary; N such units
N_FS = N*(((nbit/4)+3)*((nbit/2)-1)+2);
N_MUX = N*(((nbit/4)+3)*((nbit/2)-1)+2);
N_INV = N*nbit/2;
A = N_FS*A_FS + N_MUX*A_MUX + N_INV*A_INV;
E = N_FS*E_FS + N_MUX*E_MUX + N_INV*E_INV;
T = (((nbit/4)+1)*((nbit/2)-1)+2)*T_FS + ((nbit/2)-1)*T_MUX + T_INV; % Use the longest path
end

function [E, T, A] = sram(r, N, nbit, Nread, Tclk, digital_area, L)  % SRAM: for one head, N values total; per read cycle SRAM can process Nread values
% Tclk: read cycle time; r: number of heads; L: number of encoder layers
material = 0;   % Use copper interconnect
width = 2*tech_node*(1e-9);  % wire width
height = 4*tech_node*(1e-9); % wire height, aspect ratio AR = 2
graRcon = 0;    % graphene contact resistance (unused)
gralayer = 0;   % number of graphene layers (unused)
lmfp = 0;       % mean free path (unused)

A = r*N*nbit*Aram*L;
A_SRAM = A*((tech_node)^2)*(1e-18);
wire_length = (A_SRAM)^(1/2)+(digital_area)^(1/2); % interconnect length between SRAM and logic
[~,~,cap_wire] = wire_RC(material, width, height, wire_length,graRcon,gralayer,lmfp);
E_wire = 0.5*cap_wire*(Vdd^2);
E = r*N*nbit*Eram + r*N*nbit*E_wire;
T = Tclk*(N/Nread); % each read cycle can fetch at most Nread values
end

function [E, T, A] = LUT(r, num, nbit)  % LUT based on SRAM: per cycle, one SRAM processes num values; r such SRAMs
T_nand = 4.68e-12;
T_inv = 3.12e-12;
A_SA = 1671.84; % size of one sense amplifier
E_SA = 21.6e-16; % energy of one sense amplifier

% Delay of SRAM decoder
% Assume decoder is a tree built by NAND and INV gates
if log2(2^nbit) ~= floor(log2(2^nbit)) % Check if integer
    result1 = log2(((floor(log2(2^nbit)) + 1) *0.5));
    if log2(result1) ~= floor(log2(result1)) % Check if integer
        num_stage = floor(log2(result1)) + 2;
    else
        num_stage = log2(result1) + 1;
    end
else
    if log2(log2(2^nbit)) ~= floor(log2(log2(2^nbit))) % Check if integer
        num_stage = floor(log2(log2(2^nbit))) + 2;
    else
        num_stage = log2(log2(2^nbit)) + 1;
    end
end
T_decoder = num_stage*(T_nand + T_inv);

T_SA = 30e-12; % SRAM sense amplifier delay
A = r*((2^nbit)*2*nbit)*Aram + r*A_SA*nbit;
E = r*((2^nbit)*2*nbit)*Eram+ r*E_SA*nbit;
[T_wire] = SRAM_interconnect_delay(nbit, 2^nbit);
T = num*(tram + T_wire + T_decoder + T_SA);
end

function [max_delay] = SRAM_interconnect_delay(width_array, height_array)
    material = 0;   % Use copper interconnect
    width = 2*tech_node*(1e-9);  % wire width
    height = 4*tech_node*(1e-9); % wire height, aspect ratio AR = 2
    graRcon = 0;    % graphene contact resistance (unused)
    gralayer = 0;   % number of graphene layers (unused)
    lmfp = 0;       % mean free path (unused)

    % Compute Cgate
    Cap_gate = 1.45*1e-15;
    Cap_drain = Cap_gate; % assume drain capacitance equals gate capacitance
    R_nmos = 14.45e3;     % assume L=6F, W=4F

    % Longest horizontal wire length
    length_h = width_array * 11.2e-8;  % assume the width of a 6T SRAM cell is 11.2e-8
    % Call wire_RC to compute resistance/capacitance
    [res_h, ~, cap_h] = wire_RC(material, width, height, length_h, graRcon, gralayer, lmfp);
    % Elmore delay for horizontal direction
    delay_h = 0.4*res_h*cap_h/(width_array*2) + width_array*2*(width_array*2-1)*0.4*cap_h*res_h/((width_array*2)^2) + width_array*2*(width_array*2+1)*0.4*Cap_gate*res_h/(width_array*2);

    % Longest vertical wire length
    length_v = height_array * 11.2e-8;
    % Call wire_RC to compute resistance/capacitance
    [res_v, ~, cap_v] = wire_RC(0, width, height, length_v, graRcon, gralayer, lmfp);
    % Elmore delay for vertical direction
    delay_v = (0.5*height_array*cap_v*res_v/height_array + height_array*(height_array-1)*0.5*cap_v*res_v/((height_array)^2) + height_array*(height_array+1)*0.5*Cap_drain*res_v/height_array + height_array*(height_array-1)*1.5*Cap_drain*res_v/height_array)*0.223;

    % Total worst-case delay
    max_delay = delay_h + delay_v;

    % Debug prints (optional)
    % fprintf('Max vertical wire length: %.3e m\n', length_v);
    % fprintf('Max horizontal wire length: %.3e m\n', length_h);
    % fprintf('Max delay: %.3e s\n', max_delay);
end

%% z_interconnect_Rpu_Cpu
% Electrical Engineering, The University of Texas at Arlington (UTA)
% Zhenlin Pei (zhenlin.pei@mavs.uta.edu)

%% Version History
% 05.21.2024: Version 1
% - Compute resistance per unit length (RPU) and capacitance per unit length (CPU)
% - Based on interconnect material, width, and height

function [res,res_cont,cap] = wire_RC(material, width, height, length,graRcon,gralayer,lmfp)

R = 0.5; p_size = 0.5;  % Cu interconnect
lambda = 38e-9; % Cu mean free path (MFP)
del_gra = 0.335e-9; % (m) spacing between two graphene layers
% eulersnumber = 2.7182818284; % Euler's number for natural logarithm
hvalue = 6.62607004e-34; % Planck constant (m^2 kg / s)
evalue = 1.6e-19; % electron charge (C)
scalingmfp = 2.03; % scaling factor for MFP
rq = 12.9e3; % ohm
kcd = 1.43e18; % average channel density
barrier = 3e-9; % (m) Cu barrier thickness
% graRcon = 100; % ohm*um

res_cont = 0;

if material == 0 % Cu interconnect

    %% wire.cc
    % Variables use m and ohm. For rho, please refer to rhorho.m
    % For RPU, aspect ratio considers barrier.
    grain_eff_cfg = 1; % grain_eff_cfg = 3 for Gra+Cu
    ar = (height-barrier)/(width-2*barrier);
    alpha_scatter = lambda/(grain_eff_cfg*min((width-2*barrier),(height-barrier)))*R/(1-R);
    rho = 1.67e-8*(1/3./(1./3-alpha_scatter./2+alpha_scatter.^2-alpha_scatter.^3*log(1+1/alpha_scatter))+.45.*(1-p_size).*(1+ar)./ar*lambda./((width-2*barrier)));

    rpu = rho /(ar*(width-2*barrier)*(width-2*barrier));
    res = rpu*length;
    R_qc_gra = 0;
end

%% Raphael CPU fitting under ar=0.1:0.1:3
ar = height./width;

cpu =  ((6.353081e-11)*ar + (1.280564e-10)); % F/m
lpu = (3.865760e-09)*ar^4 + (-3.114106e-08)*ar^3 + (9.755482e-08)*ar^2 + (-1.688940e-07)*ar + (3.191250e-07); % (H/m)
cm = (3.079641e-11)*ar + (8.040714e-12); % F/m
epsilon = 8.854e-12; % F/m
diel = 3.5;
d = width;
cmo = diel*epsilon*width^2/2.8e-8; % assume clock wire spacing ~1um
lm = (-4.316812e-10)*ar^4 + (4.067811e-09)*ar^3 + (-1.605066e-08)*ar^2 + (3.571274e-08)*ar + (2.409236e-08); % (H/m)

cap = cpu*length;

Cwire = cap;
%C2 = cmo*length/2 + cm*length;

%% Displaying the results (optional)
% fprintf('Interconnect Material = %d (0:Cu,1:Gra+Ru,2:Gra+Cu,3:Thick Gra)\n',material);
% fprintf('Width = %d (nm)\n',width*1e9);
% fprintf('Height = %d (nm)\n',height*1e9);
% fprintf('Rpu = %.3e (ohm/m)\n',rpu);
% fprintf('Cpu = %.3e (F/m)\n',cpu);
% fprintf('Rwire = %.3e (ohm)\n',res);
% fprintf('Cwire = %.3e (F)\n',Cwire);
% fprintf('cm = %d (F/m)\n',cm);
% fprintf('cmo = %d (F/m)\n',cmo);

end
end