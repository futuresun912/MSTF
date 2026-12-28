function scores = mstf_dual_predict(model, views, batch_size)
%MSTF_DUAL_PREDICT Score an implicit-core model from mstf_fit(..., 'dual').
% Query views contain the same ordered, unaugmented features as in training.
    assert(isfield(model, 'references') && isfield(model, 'coefficients'));
    assert(iscell(views) && numel(views) == numel(model.factors));
    if nargin < 3
        longest = max(cellfun(@(a) size(a, 1), model.coefficients));
        width = sum(cellfun(@(a) size(a, 2), model.factors));
        batch_size = max(1, floor(2000000 / max(longest, width)));
    end
    assert(isnumeric(batch_size) && isreal(batch_size) && isscalar(batch_size) && isfinite(batch_size) && batch_size >= 1 ...
           && batch_size == floor(batch_size));
    n = size(views{1}, 1);
    counts = cellfun(@(a) size(a, 2), model.coefficients);
    scores = zeros(n, sum(counts));
    for v = 1:numel(views)
        assert((isnumeric(views{v}) || islogical(views{v})) && isreal(views{v}) && ismatrix(views{v}) && ...
               size(views{v}, 1) == n && all(isfinite(views{v}(:))) && ...
               size(views{v}, 2) + 1 == size(model.factors{v}, 1));
    end
    for first = 1:batch_size:n
        rows = first:min(n, first+batch_size-1);
        projected = cell(size(views));
        for v = 1:numel(views)
            projected{v} = [ones(numel(rows), 1), double(views{v}(rows,:))] * model.factors{v};
        end
        offset = 0;
        for g = 1:numel(counts)
            gram = projected{1} * model.references{g,1}';
            for v = 2:numel(views)
                gram = gram .* (projected{v} * model.references{g,v}');
            end
            scores(rows, offset+(1:counts(g))) = gram * model.coefficients{g};
            offset = offset + counts(g);
        end
    end
end
