function P = spr_params(spec)
%SPR_PARAMS  Calibration in Tables 2 and 3. Quantities in million barrels.
%   Order within vectors is IEA, China. Costs are in million 2025 USD.
%% World oil market (Table 2)
P.q      = 37300;     % normal annual supply, mb/yr
P.a      = P.q/2;     % demand floor a = q/2 (model convention)
P.Pb     = 70;        % baseline price, USD/bbl
P.eps    = -spec.elasticity/(1-P.a/P.q);
P.delta  = 0.95;      % annual discount factor
P.lambda = 0.10;      % share of supply lost in a disruption year (lambda_2)
P.p      = spec.p;         % T12: probability normal -> disruption (baseline 0.20)
P.v      = spec.p;         % T22: probability disruption -> disruption; v = p: serially independent

%% Players (Table 3), order [IEA China]
P.name  = {'IEA', 'China'};
P.theta = [0.16 0.125];  % import shares
P.h     = [spec.h1 2.5];   % annual holding cost, USD/bbl/yr
P.S0    = [1200 350 ];   % initial SPR stocks, mb
P.cap   = [1600 600 ];   % SPR storage capacity, mb
P.acq   = [300  100 ];   % maximum annual purchase, mb/yr
P.rel   = [1000 500 ];   % maximum annual release, mb/yr

%% IEA institutional commitment (Cases III and V)
P.SR   = spec.target; % IEA SPR target S_1^R, mb                (eq. 8)
P.rho  = 100;    % replenishment quantity rho_1, mb/yr       (eq. 9)
P.rmin = spec.min_release; % minimum emergency release r_1, mb/yr      (eq. 10)

%% Discretisation (Section 3.4)
P.step = 50;     % grid increment for stocks and transactions, mb

P.b = (P.q-P.a)*P.Pb^P.eps;
P.T = [1-P.p P.p; 1-P.v P.v];
assert(isempty(P.SR) || (P.SR >= 0 && P.SR <= P.cap(1)));
assert(isempty(P.rmin) || (P.rmin >= 0 && P.rmin <= P.rel(1)));
assert(P.rho <= P.acq(1));
end
