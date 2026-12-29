function [model, feature_norms] = mstf_fit(views, targets, hyp, query, mode, terms)
%MSTF_FIT Fit MSTF or vMSTF through the Python solver using MAT v7 exchange.
% views{g,v} is the unaugmented matrix for group g and view v.
% targets{g} has one column per task sharing those rows.
% query is an optional cell of views in MATLAB linear (column-major) order.
% hyp = [lambda1 lambda2 lambda3 alpha] selects MSTF.
% hyp = [lambda1 lambda2] selects vMSTF.
% Optional mode 'aligned' uses one group of two views, supervised L-BFGS
% for MSTF, cached ridge for vMSTF. 'sparse_start' runs the vMSTF pilot
% and up to three sweeps. 'default' retains the original solver.
% For two views and equal target sizes per group, 'paired' batches
% MSTF sweeps. 'balanced' also optimizes view scales after each sweep.
% 'profiled' solves the two-view core exactly during L-BFGS.
% 'profiled_dual' works with two or more views and uses mstf_dual_predict.
% For many latent products use 'dual' with MSTF. The result stores
% references and coefficients in place of core. Score via mstf_dual_predict.
% 'restricted' fits one group with a P-by-views product list in terms.
% Use 1 for a constant or j+1 for column j. MSTF requires two views.
% Score the compact result with mstf_restricted_predict.
% Optional second output feature_norms{v} gives the Frobenius norms of
% view-v feature slices across all tasks and other views. Element 1 is
% the constant. Only request these diagnostics when needed.
    if nargin < 5
        mode = 'default';
    end
    assert(ischar(mode) && isrow(mode) && ...
           any(strcmp(mode, {'default', 'aligned', 'sparse_start', 'paired', 'balanced', 'dual', 'profiled', 'profiled_dual', 'restricted'})));
    if nargin < 6
        terms = [];
    end
    if strcmp(mode, 'restricted')
        assert(isnumeric(terms) && isreal(terms) && ismatrix(terms) && ~issparse(terms) && ...
               ~isempty(terms) && size(terms,2) == size(views,2), 'Supply the allowed product list.');
    else
        assert(isempty(terms), 'A product list requires restricted mode.');
    end
    if nargin < 4
        query = {};
    end
    assert(iscell(views) && ismatrix(views) && iscell(targets) && size(views, 1) == numel(targets));
    assert(isvector(targets) && size(views, 2) >= 2);
    assert(iscell(query) && (isempty(query) || numel(query) == size(views, 2)));
    assert(isnumeric(hyp) && isreal(hyp) && isvector(hyp) && any(numel(hyp) == [2, 4]));
    valid = @(x) (isnumeric(x) || islogical(x)) && isreal(x) && ismatrix(x) && ~issparse(x);
    assert(all(cellfun(valid, views(:))) && all(cellfun(valid, targets(:))) && ...
           all(cellfun(valid, query(:))), 'Expected dense real matrices.');
    root = fileparts(mfilename('fullpath'));
    work = tempname();
    [created, msg] = mkdir(work);
    assert(created && isempty(msg), 'Could not make a private exchange directory.');
    cleanup = onCleanup(@() rmdir(work, 's')); %#ok<NASGU>
    want_norms = nargout > 1;
    save(fullfile(work, 'input.mat'), 'views', 'targets', 'hyp', 'query', ...
         'mode', 'terms', 'want_norms', '-v7');
    previousRoot = getenv('MSTF_BRIDGE_PATH');
    previousWork = getenv('MSTF_BRIDGE_TEMP');
    restore = onCleanup(@() reset_paths(previousRoot, previousWork)); %#ok<NASGU>
    setenv('MSTF_BRIDGE_PATH', fullfile(root, 'matlab_bridge.py'));
    setenv('MSTF_BRIDGE_TEMP', work);
    if ispc
        [code, out] = system('python "%MSTF_BRIDGE_PATH%" "%MSTF_BRIDGE_TEMP%" 2>&1');
    else
        [code, out] = system('python3 "$MSTF_BRIDGE_PATH" "$MSTF_BRIDGE_TEMP" 2>&1');
    end
    if code ~= 0
        error('mstf:bridge', 'Check the Python environment. %s', out);
    end
    model = load(fullfile(work, 'output.mat'));
    if want_norms
        feature_norms = model.feature_norms;
        model = rmfield(model, 'feature_norms');
    end
end

function reset_paths(previousRoot, previousWork)
    setenv('MSTF_BRIDGE_PATH', previousRoot);
    setenv('MSTF_BRIDGE_TEMP', previousWork);
end
