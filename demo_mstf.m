% Exercise both solvers and verify scores against direct MATLAB contractions.
rng(42);
X = {randn(100, 7), randn(100, 5)};
Y = {X{1}(:, 1:2) .* X{2}(:, 2:3)};
Q = {randn(20, 7), randn(20, 5)};
left = [ones(20, 1), Q{1}];
right = [ones(20, 1), Q{2}];
modes = {'default','default','aligned','aligned','sparse_start','paired','balanced'};
configs = {[.001 .001 .001 .4], [.001 .001], [.001 .001 .001 .4], ...
           [.001 .001], [10 .1], [.001 .001 .001 .4], [.001 .001 .001 .4]};
for i = 1:numel(modes)
    [fit, norms] = mstf_fit(X, Y, configs{i}, Q, modes{i});
    squared = zeros(size(left,2), size(right,2));
    assert(all(diff(fit.history) <= 1e-10));
    for t = 1:2
        W = fit.core(:, :, t);
        if ~isempty(fit.factors)
            W = fit.factors{1} * W * fit.factors{2}';
        end
        squared = squared + W.^2;
        scores = sum((left * W) .* right, 2);
        assert(max(abs(scores - fit.predictions(:, t))) < 1e-9);
    end
    assert(norm(norms{1} - sqrt(sum(squared,2))) < 1e-9);
    assert(norm(norms{2} - sqrt(sum(squared,1))') < 1e-9);
    fprintf('%s, %d penalties, %d iterations, score check passed.\n', ...
            modes{i}, min(3, numel(configs{i})), numel(fit.history));
end
% Different sample counts, different numbers of targets and three views.
A = {randn(16,3), randn(16,4), randn(16,5);
     randn(21,3), randn(21,4), randn(21,5)};
B = {randn(16,1); randn(21,2)};
query = {randn(11,3), randn(11,4), randn(11,5)};
dual = mstf_fit(A, B, [.02 .03 .025 .5], query, 'dual');
assert(~isfield(dual, 'core') && isequal(size(dual.predictions), [11,3]));
assert(norm(dual.predictions - mstf_dual_predict(dual, query, 4), 'fro') < 1e-9);
disp('Dual core scoring passed for two groups of three views.');
% Four equal-width views expose row-major vs column-major query order.
V = {randn(22,2), randn(22,2), randn(22,2), randn(22,2)};
T = {V{2}(:,1) - 2*V{3}(:,2)};
Q = {randn(5,2), randn(5,2); randn(5,2), randn(5,2)};
m = mstf_fit(V, T, [.002 .002 .002 .65], Q, 'dual');
assert(norm(m.predictions - mstf_dual_predict(m, Q)) < 1e-9);
assert(norm(m.predictions - mstf_dual_predict(m, Q.')) > 1e-5);
disp('MATLAB query order passed for a two-by-two view cell.');
% Both profiled solvers share the scoring formats of their ALS counterparts.
u = mstf_fit(X, Y, [.002 .004 .001 .4], {left(:,2:end), right(:,2:end)}, 'profiled');
W = u.factors{1} * u.core(:,:,1) * u.factors{2}';
assert(max(abs(u.predictions(:,1) - sum((left*W).*right,2))) < 1e-9);
v = mstf_fit(A, B, [.02 .03 .025 .5], query, 'profiled_dual');
assert(norm(v.predictions - mstf_dual_predict(v, query, 3), 'fro') < 1e-9);
disp('Explicit and implicit profiled scoring passed.');
% The same one-based product list works for both tensor objectives.
terms = [1 1; 2 1; 1 3; 2 3; 3 4];
q_mask = {left(:,2:end), right(:,2:end)};
for h = {[.005 .004 .003 .6], [.005 .004]}
    [model, norms] = mstf_fit(X, Y, h{1}, q_mask, 'restricted', terms);
    expected_sq = accumarray(terms(:,1), sum(model.coefficients.^2,2), [size(left,2) 1]);
    assert(norm(norms{1} - sqrt(expected_sq)) < 1e-9);
    expected = [ones(size(left,1),1), q_mask{1}(:,1), q_mask{2}(:,2), ...
                q_mask{1}(:,1).*q_mask{2}(:,2), q_mask{1}(:,2).*q_mask{2}(:,3)] * model.coefficients;
    assert(norm(expected - model.predictions, 'fro') < 1e-9);
    assert(norm(expected - mstf_restricted_predict(model, q_mask, 2), 'fro') < 1e-9);
end
disp('Restricted MSTF and vMSTF scoring passed.');
