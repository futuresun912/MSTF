function scores = mstf_restricted_predict(model, query, block)
%MSTF_RESTRICTED_PREDICT Score a compact mask without the full product.
% Query is a cell array of unaugmented matrices in column-major order.
    if nargin < 3
        block = max(1, floor(2e6 / size(model.terms, 1)));
    end
    assert(isnumeric(block) && isreal(block) && isscalar(block) && ...
           isfinite(block) && block >= 1 && block == floor(block));
    assert(iscell(query) && numel(query) == numel(model.dims));
    n = size(query{1}, 1);
    assert(n > 0);
    for j = 1:numel(query)
        x = query{j};
        assert((isnumeric(x) || islogical(x)) && isreal(x) && ismatrix(x) && ...
               isequal(size(x), [n, double(model.dims(j))-1]) && all(isfinite(x(:))));
    end
    scores = zeros(n, size(model.coefficients, 2));
    for first = 1:block:n
        rows = first:min(first+block-1, n);
        design = ones(numel(rows), size(model.terms, 1));
        for j = 1:numel(query)
            ids = model.terms(:, j);
            keep = ids > 1;
            design(:, keep) = design(:, keep) .* double(query{j}(rows, ids(keep)-1));
        end
        scores(rows,:) = design * model.coefficients;
    end
end
