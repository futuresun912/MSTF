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
    fit = mstf_fit(X, Y, configs{i}, Q, modes{i});
    assert(all(diff(fit.history) <= 1e-10));
    for t = 1:2
        W = fit.core(:, :, t);
        if ~isempty(fit.factors)
            W = fit.factors{1} * W * fit.factors{2}';
        end
        scores = sum((left * W) .* right, 2);
        assert(max(abs(scores - fit.predictions(:, t))) < 1e-9);
    end
    fprintf('%s, %d penalties, %d iterations, score check passed.\n', ...
            modes{i}, min(3, numel(configs{i})), numel(fit.history));
end
