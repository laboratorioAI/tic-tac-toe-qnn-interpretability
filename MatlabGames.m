clc; close all; clear;

% Cargar librerias y modelo QNN entrenado.
scriptDir = fileparts(mfilename('fullpath'));
rootDir = fullfile(scriptDir, '..', '..');
addpath(fullfile(rootDir, 'Toolbox Single Output Multilayer NN Regression'));
addpath(fullfile(rootDir, 'Toolbox TicTacToe'));
addpath(fullfile(rootDir, 'Toolbox MinimaxTree'));
addpath(fullfile(rootDir, 'Toolbox QNN TicTacToe'));
addpath(fullfile(rootDir, 'Agents'));

disp('Cargando QNN...');
load(fullfile(rootDir, 'QNN_Trained_Model.mat'));

% Configuracion del experimento.
num_games = 10000;
epsilon_QNN = 0.50;
epsilon_QNN_opponent = 0.70; % QNN explorador para romper simetria

mix_qnn_qnn = 0.10;
mix_qnn_random = 0.70;
mix_qnn_tree = 0.20;

% Warm-start aleatorio para aumentar diversidad de contextos iniciales.
usar_warm_start_random = true;
warm_start_prob = 0.50;      % Fraccion de partidas con apertura random
warm_start_min_moves = 1;    % Min jugadas random iniciales
warm_start_max_moves = 4;    % Max jugadas random iniciales

% Deduplicacion exacta: el pool global para Python conserva una sola copia
% de cada matriz 5x5. No usa firmas conceptuales ni firmas de estado.
eliminar_tableros_repetidos_exactos = true;

half_games = floor(num_games / 2);
history_games = cell(1, num_games);
meta = cell(1, num_games);
meta_details = cell(1, num_games);

% Preparar tipos de partida. Con mezcla exacta se respetan las proporciones
% configuradas, ajustadas al numero total de partidas.
game_type_schedule = cell(1, num_games);
mix_values = [mix_qnn_qnn, mix_qnn_random, mix_qnn_tree];
mix_names = {'qnn_qnn', 'qnn_random', 'qnn_tree'};

if abs(sum(mix_values) - 1) > 1e-9
    error('La suma de mix_qnn_qnn + mix_qnn_random + mix_qnn_tree debe ser 1.');
end

exact_counts_raw = mix_values * num_games;
exact_counts = floor(exact_counts_raw);
remaining_games = num_games - sum(exact_counts);
[~, remainder_order] = sort(exact_counts_raw - exact_counts, 'descend');

for k = 1:remaining_games
    exact_counts(remainder_order(k)) = exact_counts(remainder_order(k)) + 1;
end

schedule_idx = 1;
for k = 1:numel(mix_names)
    next_idx = schedule_idx + exact_counts(k) - 1;
    game_type_schedule(schedule_idx:next_idx) = mix_names(k);
    schedule_idx = next_idx + 1;
end

game_type_schedule = game_type_schedule(randperm(num_games));

for game = 1:num_games
    if game == 1 || mod(game, 100) == 0 || game == num_games
        fprintf('Generando partida %d/%d\n', game, num_games);
    end

    if game <= half_games
        smartPlayerId = 1;
    else
        smartPlayerId = 2;
    end
    game_type = game_type_schedule{game};
    
    board = zeros(5,5); 
    game_over = false;
    winner = 0;
    outcome = 'in_progress';
    if rand > 0.5
        currentPlayerId = 1;
        starterPlayerId = currentPlayerId;
    else
        currentPlayerId = 2;
        starterPlayerId = currentPlayerId;
    end
    
    match_history = cell(1, 25);
    saved_board_count = 0;

    % Apertura aleatoria opcional, tambien guardada en historial.
    if usar_warm_start_random && (rand < warm_start_prob)
        n_opening_random = randi([warm_start_min_moves, warm_start_max_moves]);
    else
        n_opening_random = 0;
    end

    for move_idx = 1:n_opening_random
        [r, c] = playRandomly5x5(board);
        board(r, c) = currentPlayerId;
        saved_board_count = saved_board_count + 1;
        match_history{saved_board_count} = board;

        % Revisar si la partida termina durante el warm-start.
        status = checkBoard5x5(board);
        if isfield(status,'state') && (strcmp(status.state,'win') || strcmp(status.state,'draw'))
            outcome = status.state;
            if strcmp(status.state,'win') && isfield(status,'winner')
                winner = status.winner;
            end
            game_over = true;
            break;
        elseif all(board(:) ~= 0)
            outcome = 'draw';
            game_over = true;
            break;
        end

        currentPlayerId = 3 - currentPlayerId;
    end

    while ~game_over
        
        if currentPlayerId == smartPlayerId
            [row, col] = playQNNAgentSaul(board, weights, transferFunctions, options, currentPlayerId, epsilon_QNN);
            board(row, col) = currentPlayerId;
        else
            if strcmp(game_type, 'qnn_qnn')
                [row, col] = playQNNAgentSaul(board, weights, transferFunctions, options, currentPlayerId, epsilon_QNN_opponent);
                board(row, col) = currentPlayerId;
            elseif strcmp(game_type, 'qnn_tree')
                [row, col] = playAgentTree(board, currentPlayerId);
                board(row, col) = currentPlayerId;
            else
                [row, col] = playRandomly5x5(board);
                board(row, col) = currentPlayerId;
            end
        end
        
        saved_board_count = saved_board_count + 1;
        match_history{saved_board_count} = board;
        
        status = checkBoard5x5(board);
        
        if isfield(status,'state') && strcmp(status.state,'win')
            winner = status.winner; 
            outcome = 'win';
            game_over = true;
            
        elseif isfield(status,'state') && strcmp(status.state,'draw')
            outcome = 'draw';
            game_over = true;
            
        elseif all(board(:) ~= 0) 
            outcome = 'draw';
            game_over = true;
        end
        
        currentPlayerId = 3 - currentPlayerId;
    end
    
    match_history = match_history(1:saved_board_count);
    history_games{game} = match_history;
    meta{game} = game_type;
    meta_details{game} = struct( ...
        'game_type', game_type, ...
        'smartPlayerId', smartPlayerId, ...
        'starterPlayerId', starterPlayerId, ...
        'warm_start_moves', n_opening_random, ...
        'num_saved_boards', numel(match_history), ...
        'outcome', outcome, ...
        'winner', winner);
end

% Preparar guardado para Python.
outputDir = fullfile(scriptDir, 'data');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
outputFile = fullfile(outputDir, sprintf('partidas_para_python_%d_partidas.mat', num_games));

diversity_report = struct();

n_boards_raw = sum(cellfun(@numel, history_games));
boards_all_raw = cell(n_boards_raw, 1);
board_game_idx_raw = zeros(n_boards_raw, 1);
board_move_idx_raw = zeros(n_boards_raw, 1);
board_type_raw = cell(n_boards_raw, 1);
board_idx = 0;

for g = 1:numel(history_games)
    game_history = history_games{g};
    for m = 1:numel(game_history)
        board_idx = board_idx + 1;
        boards_all_raw{board_idx, 1} = game_history{m};
        board_game_idx_raw(board_idx, 1) = g;
        board_move_idx_raw(board_idx, 1) = m;
        board_type_raw{board_idx, 1} = meta{g};
    end
end

raw_board_rows = zeros(n_boards_raw, 25);
for i = 1:n_boards_raw
    board_i = boards_all_raw{i};
    raw_board_rows(i, :) = board_i(:)';
end

if eliminar_tableros_repetidos_exactos && n_boards_raw > 0
    [unique_board_rows_raw, unique_board_idx] = unique(raw_board_rows, 'rows', 'stable');
else
    unique_board_rows_raw = raw_board_rows;
    unique_board_idx = (1:n_boards_raw)';
end

boards_all = boards_all_raw(unique_board_idx);
board_game_idx = board_game_idx_raw(unique_board_idx);
board_move_idx = board_move_idx_raw(unique_board_idx);
board_type = board_type_raw(unique_board_idx);
n_boards_total = numel(boards_all);

if n_boards_total > 1
    perm_boards = randperm(n_boards_total);
else
    perm_boards = 1:n_boards_total;
end

boards_all_shuffled = boards_all(perm_boards);
board_game_idx_shuffled = board_game_idx(perm_boards);
board_move_idx_shuffled = board_move_idx(perm_boards);
board_type_shuffled = board_type(perm_boards);

% Reporte de diversidad: cuantos tableros son realmente distintos.
board_rows = zeros(n_boards_total, 25);
marks_per_board = zeros(n_boards_total, 1);
for i = 1:n_boards_total
    board_i = boards_all{i};
    board_rows(i, :) = board_i(:)';
    marks_per_board(i) = nnz(board_i);
end

if n_boards_total > 0
    unique_board_rows = unique(board_rows, 'rows');
    n_unique_boards = size(unique_board_rows, 1);
else
    n_unique_boards = 0;
end

if n_boards_raw > 0
    n_unique_boards_raw = size(unique_board_rows_raw, 1);
else
    n_unique_boards_raw = 0;
end

n_duplicate_boards = n_boards_total - n_unique_boards;
n_duplicate_boards_raw = n_boards_raw - n_unique_boards_raw;
if n_boards_total > 0
    unique_ratio = n_unique_boards / n_boards_total;
    duplicate_ratio = n_duplicate_boards / n_boards_total;
    min_marks = min(marks_per_board);
    max_marks = max(marks_per_board);
    mean_marks = mean(marks_per_board);
else
    unique_ratio = 0;
    duplicate_ratio = 0;
    min_marks = 0;
    max_marks = 0;
    mean_marks = 0;
end

if n_boards_raw > 0
    unique_ratio_raw = n_unique_boards_raw / n_boards_raw;
    duplicate_ratio_raw = n_duplicate_boards_raw / n_boards_raw;
else
    unique_ratio_raw = 0;
    duplicate_ratio_raw = 0;
end

diversity_report.total_games = numel(history_games);
diversity_report.total_boards = n_boards_total;
diversity_report.total_boards_raw = n_boards_raw;
diversity_report.total_boards_filtered = n_boards_total;
diversity_report.filtered_out_boards = n_boards_raw - n_boards_total;
diversity_report.exact_dedup_enabled = eliminar_tableros_repetidos_exactos;
diversity_report.removed_exact_duplicate_boards = n_boards_raw - n_boards_total;
diversity_report.unique_boards = n_unique_boards;
diversity_report.unique_boards_raw = n_unique_boards_raw;
diversity_report.duplicate_boards = n_duplicate_boards;
diversity_report.duplicate_boards_raw = n_duplicate_boards_raw;
diversity_report.unique_ratio = unique_ratio;
diversity_report.unique_ratio_raw = unique_ratio_raw;
diversity_report.duplicate_ratio = duplicate_ratio;
diversity_report.duplicate_ratio_raw = duplicate_ratio_raw;
diversity_report.min_marks = min_marks;
diversity_report.max_marks = max_marks;
diversity_report.mean_marks = mean_marks;
diversity_report.game_type_counts = struct( ...
    'qnn_qnn', sum(strcmp(meta, 'qnn_qnn')), ...
    'qnn_random', sum(strcmp(meta, 'qnn_random')), ...
    'qnn_tree', sum(strcmp(meta, 'qnn_tree')));
diversity_report.outcome_counts = struct( ...
    'wins', sum(cellfun(@(x) strcmp(x.outcome, 'win'), meta_details)), ...
    'draws', sum(cellfun(@(x) strcmp(x.outcome, 'draw'), meta_details)));
diversity_report.warm_start_games = sum(cellfun(@(x) x.warm_start_moves > 0, meta_details));
diversity_report.warm_start_total_moves = sum(cellfun(@(x) x.warm_start_moves, meta_details));

save(outputFile, ...
    'history_games', ...
    'meta', ...
    'meta_details', ...
    'diversity_report', ...
    'boards_all_raw', ...
    'board_game_idx_raw', ...
    'board_move_idx_raw', ...
    'board_type_raw', ...
    'boards_all_shuffled', ...
    'board_game_idx_shuffled', ...
    'board_move_idx_shuffled', ...
    'board_type_shuffled');

fprintf('Archivo guardado: %s\n', outputFile);
fprintf('Total partidas: %d | Tableros raw: %d | Tableros unicos para Python: %d\n', ...
    numel(history_games), n_boards_raw, n_boards_total);
fprintf('Tableros repetidos exactos removidos: %d\n', n_boards_raw - n_boards_total);
fprintf('Tableros unicos finales: %d | Duplicados finales: %d | Ratio unico final: %.2f%%\n', ...
    n_unique_boards, n_duplicate_boards, unique_ratio * 100);
fprintf('Tableros unicos raw: %d | Duplicados raw: %d | Ratio unico raw: %.2f%%\n', ...
    n_unique_boards_raw, n_duplicate_boards_raw, unique_ratio_raw * 100);
fprintf('Tipos: qnn_qnn=%d | qnn_random=%d | qnn_tree=%d\n', ...
    diversity_report.game_type_counts.qnn_qnn, ...
    diversity_report.game_type_counts.qnn_random, ...
    diversity_report.game_type_counts.qnn_tree);
fprintf('Warm-start: %d partidas | %d jugadas random iniciales totales\n', ...
    diversity_report.warm_start_games, diversity_report.warm_start_total_moves);
fprintf('Marcas por tablero: min=%d | promedio=%.2f | max=%d\n', ...
    diversity_report.min_marks, diversity_report.mean_marks, diversity_report.max_marks);
fprintf('Se guardo pool global mezclado en boards_all_shuffled.\n');
