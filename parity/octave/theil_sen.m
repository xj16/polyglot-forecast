#!/usr/bin/env octave
## Octave / MATLAB-compatible port of the Theil-Sen routine for parity.
##
## Reads a CSV with columns x,y (with header) from the path given as the first
## command-line argument, or from stdin, and prints "<slope> <intercept>" with
## 12 significant digits, matching the Python/R/Julia ports byte-for-byte.
##
## Written in the common MATLAB/Octave subset: no Octave-only syntax, so this
## file runs unmodified under MATLAB as well (label: MATLAB/Octave-compatible).

1;  % mark this as a script file, not a function file

function m = median_exact(v)
  s = sort(v(:));
  n = numel(s);
  if n == 0
    error('median of empty sequence');
  end
  mid = floor(n / 2);
  if mod(n, 2) == 1
    m = s(mid + 1);        % MATLAB/Octave are 1-indexed
  else
    m = 0.5 * (s(mid) + s(mid + 1));
  end
end

function [slope, intercept] = theil_sen(x, y)
  x = x(:);
  y = y(:);
  n = numel(x);
  if n ~= numel(y)
    error('x and y must have the same length');
  end
  if n < 2
    error('need at least two points');
  end
  slopes = [];
  for i = 1:(n - 1)
    for j = (i + 1):n
      dx = x(j) - x(i);
      if dx ~= 0.0
        slopes(end + 1) = (y(j) - y(i)) / dx;
      end
    end
  end
  if isempty(slopes)
    error('need at least two distinct x values');
  end
  slope = median_exact(slopes);
  intercept = median_exact(y - slope .* x);
end

function [x, y] = read_xy(path)
  ## Read a two-column CSV, skipping a non-numeric header row if present.
  if isempty(path)
    fid = stdin;
  else
    fid = fopen(path, 'r');
    if fid < 0
      error('cannot open file: %s', path);
    end
  end
  x = [];
  y = [];
  first = true;
  while true
    line = fgetl(fid);
    if ~ischar(line)
      break;
    end
    line = strtrim(line);
    if isempty(line)
      continue;
    end
    line = strrep(line, ',', ' ');
    parts = strsplit(line);
    if numel(parts) < 2
      continue;
    end
    a = str2double(parts{1});
    b = str2double(parts{2});
    if first
      first = false;
      if isnan(a) || isnan(b)
        continue;  % header row
      end
    end
    x(end + 1) = a;
    y(end + 1) = b;
  end
  if fid ~= stdin
    fclose(fid);
  end
end

function main()
  args = argv();
  if numel(args) >= 1
    path = args{1};
  else
    path = '';
  end
  [x, y] = read_xy(path);
  [slope, intercept] = theil_sen(x, y);
  printf('%.12g %.12g\n', slope, intercept);
end

main();
