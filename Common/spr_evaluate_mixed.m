function S = spr_evaluate_mixed(M, P, sg)
%SPR_EVALUATE_MIXED  Exact evaluation of stationary (possibly mixed) strategies.
%
%   S = SPR_EVALUATE_MIXED(M, P, sg) evaluates the strategies in sg:
%     sg.x    ns x n1       probability that the IEA chooses next stock U(u)
%     sg.rho  ns x n1 x n2  probability that China answers u with next stock
%                           W(w) (in the simultaneous game the same for all u)
%   A pure policy is the special case with one entry equal to 1 per state.
%   Output: S.V1, S.V2 present values (sparse linear solve), S.mean_stock,
%   S.parts (2 x 3: price exposure, transactions, holding, at x0),
%   S.normal the stocks reached from x0 after many normal years.

ns = M.ns;  n1 = M.n1;  n2 = M.n2;  c = n1*n2;
q  = reshape(sg.x .* sg.rho, ns, c);                 % joint probability of (u,w)
assert(max(abs(sum(q, 2) - 1)) < 1e-9, 'Strategies do not sum to one.');
assert(~any(q(~reshape(M.F, ns, c)) > 0), 'Strategies use an infeasible action.');
[i, j, pr] = find(q);
Psig = sparse([i; i], [j; j + c], [pr .* P.T(M.mkt(i), 1); pr .* P.T(M.mkt(i), 2)], ns, ns);
lin  = i + ns*(j - 1);
u    = mod(j - 1, n1) + 1;  w = floor((j - 1)/n1) + 1;
s1   = M.U(u) - M.S1(i);    s2 = M.W(w) - M.S2(i);
price = M.price(lin);
E    = @(z) accumarray(i, pr .* z, [ns 1]);          % expectation over actions
A    = speye(ns) - P.delta*Psig;
hold1 = P.h(1)*M.U(u);      hold2 = P.h(2)*M.W(w);
trn1  = s1 .* price;        trn2  = s2 .* price;
C    = [E(M.C1(lin)), E(M.C2(lin)), E(trn1), E(hold1), E(trn2), E(hold2)];
V    = A \ C;
S.V1 = V(:,1);  S.V2 = V(:,2);
v0   = V(M.s0, :);
S.parts = [v0(1) - v0(3) - v0(4), v0(3), v0(4); v0(2) - v0(5) - v0(6), v0(5), v0(6)];

d = zeros(1, ns);  d(M.s0) = 1;
for t = 1:20000
    dn = d*Psig;
    if max(abs(dn - d)) < 1e-14 && t > 30, break; end
    d = dn;
end
assert(t < 20000, 'Stationary distribution failed to converge.');
S.mean_stock = [d*M.S1, d*M.S2];
% stocks reached when every year is normal
N = Psig(1:c, 1:c) ./ P.T(1, 1);  e = zeros(1, c);  e(M.s0) = 1;
for t = 1:2000, e = e*N; end
S.normal = [e*M.S1(1:c), e*M.S2(1:c)];
assert(max(e) > 1-1e-8, 'No single normal-year stock pair.');
end
