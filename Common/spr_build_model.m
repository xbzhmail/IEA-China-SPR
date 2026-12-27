function M = spr_build_model(P)
%SPR_BUILD_MODEL  Grid, feasible sets, prices and one-period costs.
%   An empty target or release field means that the rule does not apply.
%   IEA stock varies fastest, then China's stock, then the market state
%   (1 = normal, 2 = disruption). An action is stored as the index of the
%   next-period stock on the grid: u for the IEA (1..n1), w for China
%   (1..n2). The purchase (+) / release (-) is U(u)-S1, W(w)-S2.
%
%   Costs (eqs. 2-6), with s1 = U-S1 and s2 = W-S2:
%     P(i,s1,s2) = ((q(1-lambda_i) - s1 - s2 - a)/b)^(-1/eps)
%     TC_k       = theta_k*[a(P-Pb) + b/(1-eps)(P^(1-eps)-Pb^(1-eps))]
%                  + s_k*P + h_k*(S_k + s_k)
%   M.C1, M.C2 are ns x n1 x n2 arrays (state, u, w); infeasible = Inf.

st = P.step;
M.U  = (0:st:P.cap(1))';           % IEA stock grid    (33 points)
M.W  = (0:st:P.cap(2))';           % China stock grid  (13 points)
n1 = numel(M.U);  n2 = numel(M.W);  ns = 2*n1*n2;
M.n1 = n1;  M.n2 = n2;  M.ns = ns;

[xi, yi, mi] = ndgrid(1:n1, 1:n2, 1:2);
M.xi = xi(:);  M.yi = yi(:);  M.mkt = mi(:);  % mkt: 1 normal, 2 disruption
M.S1 = M.U(M.xi);  M.S2 = M.W(M.yi);

M.s0 = find(M.S1 == P.S0(1) & M.S2 == P.S0(2) & M.mkt == 1);   % x0
assert(numel(M.s0) == 1, 'Initial state not on the grid.');

%% Feasible action sets
% Physical set (7): -min(S,rbar) <= s <= min(sbar, Sbar-S)
lo1 = max(0, M.S1 - P.rel(1));   hi1 = min(P.cap(1), M.S1 + P.acq(1));
nrm = M.mkt == 1;
if ~isempty(P.SR)
    % (9) normal market: s1 >= min(S1R - S1, rho)  <=>  U >= min(S1R, S1+rho)
    lo1(nrm)  = max(lo1(nrm),  min(P.SR, M.S1(nrm) + P.rho));
end
if ~isempty(P.rmin)
    % (10) disruption: s1 <= -min(r1, S1)  <=>  U <= max(0, S1 - r1)
    hi1(~nrm) = min(hi1(~nrm), max(0, M.S1(~nrm) - P.rmin));
end
lo2 = max(0, M.S2 - P.rel(2));   hi2 = min(P.cap(2), M.S2 + P.acq(2));
M.F1 = (M.U' >= lo1) & (M.U' <= hi1);          % ns x n1
M.F2 = (M.W' >= lo2) & (M.W' <= hi2);          % ns x n2
M.F  = M.F1 & reshape(M.F2, ns, 1, n2);        % ns x n1 x n2
assert(all(any(M.F1, 2)) && all(any(M.F2, 2)), 'Empty feasible action set.');

%% Prices and one-period costs for every (state, u, w)
s1 = reshape(M.U, 1, n1) - M.S1;                       % ns x n1
s2 = reshape(M.W, 1, 1, n2) - reshape(M.S2, ns, 1, 1); % ns x 1 x n2
Q  = P.q * (1 - P.lambda * (M.mkt == 2));              % supply Q(i), eq. (2)
net = Q - s1 - s2 - P.a;                               % ns x n1 x n2
assert(all(net(M.F) > 0), 'Price undefined for some feasible action pair.');
price = (net / P.b) .^ (-1/P.eps);                     % eq. (4)
ins = P.a*(price - P.Pb) + P.b/(1-P.eps)*(price.^(1-P.eps) - P.Pb^(1-P.eps));  % eq. (6) without theta_k
C1 = P.theta(1)*ins + s1.*price + P.h(1)*reshape(M.U, 1, n1);
C2 = P.theta(2)*ins + s2.*price + P.h(2)*reshape(M.W, 1, 1, n2);
C1(~M.F) = Inf;  C2(~M.F) = Inf;  price(~M.F) = NaN;
M.C1 = C1;  M.C2 = C2;  M.price = price;
end
