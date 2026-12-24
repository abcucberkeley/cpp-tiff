function test_matlab(mexDir)
% Smoke test for the compiled MATLAB mex files: write small volumes, read them
% back, and check the data survives the round trip -- across every supported
% class, each compression, 2D and 3D, striped and tiled, grayscale, RGB and
% RGBA, plus z-range reads, planar color files and getImageSizeMex. Errors
% (non-zero exit under `matlab -batch`) on any failure so Jenkins fails the build.
%
% With no argument it auto-detects the platform's mex folder (matching the
% compile_*.m scripts), so Jenkins can call it quote-free right after compiling:
%   matlab -batch "compile_getImageSizeMex;compile_parallelReadTiff;compile_parallelWriteTiff;addpath ../tests;test_matlab;exit"
% Or pass an explicit folder: test_matlab('../linux')
    if nargin < 1
        if ispc
            mexDir = '../windows';
        elseif ismac
            if strcmp(computer, 'MACI64')
                mexDir = '../mac';
            else
                mexDir = '../macArm';
            end
        else
            mexDir = '../linux';
        end
    end
    addpath(mexDir);

    tmp = tempname;
    mkdir(tmp);
    cleanup = onCleanup(@() rmdirQuiet(tmp)); %#ok<NASGU>

    rng(1234567);
    types = {'uint8','int8','uint16','int16','uint32','int32','single', ...
             'uint64','int64','double'};
    comps = {'none','lzw','zstd'};
    tiles = [0 16];   % 0 = striped. 16 tiles a 24x40 image 2x3, ragged both ways.
    nchecked = 0;

    % 1. Every class x compression x {striped, tiled} x {2D, 3D}.
    for k = 1:numel(types)
        t = types{k};
        for ci = 1:numel(comps)
            for tile = tiles
                for is3d = [true false]
                    if is3d, sz = [24 40 3]; else, sz = [24 40]; end
                    data = makeData(sz, t);
                    tag = sprintf('%s/%s/tile%d/%dD', t, comps{ci}, tile, numel(sz));

                    f = fullfile(tmp, sprintf('rt_%s_%s_%d_%d.tif', t, comps{ci}, tile, numel(sz)));
                    parallelWriteTiff(f, data, 'w', comps{ci}, tile);

                    back = parallelReadTiff(f);
                    assert(isa(back, t),            '%s: class %s', tag, class(back));
                    assert(isequal(size(back), sz), '%s: size mismatch', tag);
                    assert(isequal(back, data),     '%s: data mismatch', tag);

                    % A garbage z (reading past the dimension array for 2D input)
                    % blows the file up, so guard the size as well as the data.
                    raw = prod(sz) * numel(typecast(cast(0, t), 'uint8'));
                    d = dir(f);
                    assert(d.bytes < raw*10 + 100000, ...
                           '%s: file is %d bytes for %d bytes of data', tag, d.bytes, raw);

                    tw = tileWidthOf(f);
                    if tw >= 0
                        assert(tw == tile, '%s: TileWidth %d, expected %d', tag, tw, tile);
                    end

                    dims = getImageSizeMex(f);
                    expect = [sz 1];              % getImageSizeMex always reports z
                    assert(isequal(double(dims(1:3)), expect(1:3)), '%s: getImageSizeMex', tag);

                    delete(f);
                    nchecked = nchecked + 1;
                end
            end
        end
        fprintf('PASS  %s\n', t);
    end

    % 1b. What parallelWriteTiff does not write is refused, before any folder or
    %     file is made: a sparse matrix (its buffer holds its nonzero values
    %     only, and what followed them in MATLAB's memory was written), other
    %     classes, and empty data. (A file of a write that is not refused holds
    %     such memory: deleted whatever happens.)
    dNew = fullfile(tmp, 'refused');
    fNew = fullfile(dNew, 'x.tif');
    sp = sparse([1 5], [2 7], [3 4], 24, 40);
    bad = {'sparse', sp; 'complex sparse', sp*1i; 'sparse logical', sp > 0; 'all-zero sparse', sparse(24, 40)
           'logical', true(24, 40); 'char', repmat('a', 24, 40); 'cell', cell(24, 40); 'struct', struct('a', 1)
           'string', "abc"; 'empty', []; '0 x n', zeros(0, 5); '5-D', zeros(2, 2, 3, 2, 2)};
    for r = 1:size(bad, 1)
        id = errorOf(@() parallelWriteTiff(fNew, bad{r, 2}));
        made = exist(dNew, 'dir') ~= 0;
        rmdirQuiet(dNew);
        assert(~isempty(id), 'write: %s data was written', bad{r, 1});
        assert(~made, 'write: a refused %s write left a folder', bad{r, 1});
    end
    try
        parallelWriteTiff(fNew, sp);
    catch me
        assert(strcmp(me.identifier, 'tiff:dataTypeError') && contains(me.message, 'full(data)'), 'write: sparse: %s', me.message);
    end
    rmdirQuiet(dNew);
    % Complex data, of which the real part alone was written: refused, also
    % where every imaginary part is 0, with no folder left behind and an
    % existing file as it was; real(data) is written
    keep = fullfile(tmp, 'keep.tif');
    parallelWriteTiff(keep, magic(16));
    before = bytesOf(keep);
    x = reshape(1:24*40, 24, 40);
    for t = {complex(x, 1), single(complex(x, 1)), complex(int16(x), int16(1)), complex(x), complex(uint8(ones(4, 5, 3)))}
        for f = {fNew, keep}
            msg = messageOf(@() parallelWriteTiff(f{1}, t{1}));
            assert(contains(msg, 'real(data)'), 'write: complex %s: "%s"', class(t{1}), msg);
        end
        assert(~exist(dNew, 'dir') && isequal(bytesOf(keep), before), 'write: refused complex %s data left a folder or changed a file', class(t{1}));
        parallelWriteTiff(fNew, real(t{1}));
        assert(isequal(parallelReadTiff(fNew), real(t{1})), 'write: real(complex %s)', class(t{1}));
        rmdirQuiet(dNew);
    end
    delete(keep);
    parallelWriteTiff(fNew, full(sp));
    assert(isequal(parallelReadTiff(fNew), full(sp)), 'write: full(sparse)');
    % The other arguments: tile sizes and rgb of any numeric class or sparse;
    % not whole, NaN, Inf (which gave a tile size of any number), several that
    % differ, complex or a mode that is not text: refused
    d = makeData([64 48 3], 'uint16');
    for t = {32, single(32), int32(32), sparse(32), [32 32], sparse([32; 32])}
        parallelWriteTiff(fNew, d, 'w', 'lzw', t{1}, sparse(true));
        assert(any(tileWidthOf(fNew) == [32 -1]) && isequal(size(parallelReadTiff(fNew)), [64 48 3]), 'write: tile size %s', class(t{1}));
    end
    parallelWriteTiff(fNew, d, "w", "none", sparse(0), sparse(false));
    assert(isequal(parallelReadTiff(fNew), d), 'write: string arguments, sparse zeros');
    for t = {NaN, Inf, -16, 16.5, 8, 2^32, [16 32], sparse([0 16]), 16i, '16', true, [], {16}}
        assert(throws(@() parallelWriteTiff(fNew, d, 'w', 'lzw', t{1})), 'write: tile size %s was taken', class(t{1}));
    end
    for t = {NaN, 1i, [1 0], [], 'a', {1}}
        assert(throws(@() parallelWriteTiff(fNew, d, 'w', 'lzw', 0, t{1})), 'write: rgb %s was taken', class(t{1}));
    end
    % Text arguments: char rows and columns and string scalars work; anything
    % else is refused (a mode that was a string, a number or [] crashed MATLAB)
    f = fullfile(tmp, 'text.tif');
    for t = {"w", 'w', "wc"}
        parallelWriteTiff(string(f), d, t{1}, "lzw");
        parallelWriteTiff(f', d, t{1}, ['l'; 'z'; 'w']);
        assert(isequal(parallelReadTiff(string(f)), d) && isequal(getImageSizeMex(string(f)), [64 48 3]), 'write: text arguments');
    end
    for t = {5, [], sparse(1), {'w'}, ["w" "w"], ["w"; "w"], strings(0), string(NaN), feval('missing'), ['w '; 'lz'], true, struct()}
        fns = {@() parallelWriteTiff(f, d, t{1}), @() parallelWriteTiff(f, d, 'w', t{1}), @() parallelWriteTiff(t{1}, d), ...
               @() parallelReadTiff(t{1}), @() getImageSizeMex(t{1})};
        for k = 1:numel(fns)
            assert(throws(fns{k}), 'text argument %d of class %s was taken', k, class(t{1}));
        end
    end
    assert(throws(@() parallelReadTiff('')) && throws(@() getImageSizeMex("")) && throws(@() parallelWriteTiff('', d)), 'an empty file name');
    delete(f);
    rmdirQuiet(dNew);
    assert(throws(@() parallelWriteTiff(fNew, d, 'x')) && ~exist(dNew, 'dir'), 'write: an unknown mode was taken, or left a folder');
    fprintf('PASS  refused arguments\n');

    % 1c. A slice that would read wrong fails the reads that hold it, with an
    %     error that says which directory it is and what it holds; files of
    %     16-bit floats, which came back as uint16 arrays of their bits, fail
    %     with one that says so.
    d = makeData([24 40 5], 'uint16');
    f = fullfile(tmp, 'odd.tif');
    for t = {0, 16}
        parallelWriteTiff(f, d, 'w', 'lzw', t{1});
        setSampleFormat(f, 4, 3);
        for z = {{}, {[4 4]}, {[2 5]}}
            msg = messageOf(@() parallelReadTiff(f, z{1}{:}));
            assert(contains(msg, 'Directory 3 holds samples of another type') && contains(msg, 'odd.tif') && contains(msg, 'counted from 0'), 'odd slice: "%s"', msg);
        end
        assert(isequal(parallelReadTiff(f, [1 3]), d(:, :, 1:3)) && isequal(parallelReadTiff(f, [5 5]), d(:, :, 5)), 'odd slice: the others');
        parallelWriteTiff(f, d, 'w', 'lzw', t{1});
        setSampleFormat(f, 1:5, 3);
        msg = messageOf(@() parallelReadTiff(f));
        assert(contains(msg, '16-bit floating-point') && contains(msg, 'Python'), '16-bit floats: "%s"', msg);
        assert(isequal(getImageSizeMex(f), [24 40 5]), '16-bit floats: getImageSizeMex');
    end
    delete(f);
    fprintf('PASS  slices that would read wrong\n');

    % 2. z-range reads (1-indexed, inclusive), striped and tiled.
    vol = makeData([40 50 6], 'uint16');
    for tile = tiles
        f = fullfile(tmp, sprintf('zr_%d.tif', tile));
        parallelWriteTiff(f, vol, 'w', 'lzw', tile);
        assert(isequal(parallelReadTiff(f), vol), 'zrange tile%d: full read', tile);
        ranges = {[1 2], [3 5], [5 6], [4 4]};
        for r = 1:numel(ranges)
            a = ranges{r}(1); b = ranges{r}(2);
            sub = parallelReadTiff(f, [a b]);
            assert(isequal(sub, vol(:,:,a:b)), 'zrange tile%d: [%d %d]', tile, a, b);
        end
        % Any numeric class, as a row or a column
        assert(isequal(parallelReadTiff(f, int32([2 3])), vol(:,:,2:3)), 'zrange tile%d: int32 range', tile);
        assert(isequal(parallelReadTiff(f, uint8([5; 6])), vol(:,:,5:6)), 'zrange tile%d: uint8 column range', tile);
        % Reversed, starting at 0, past the end, not whole numbers, or not two:
        % refused (a reversed range was read as no slices and crashed the reader)
        % (a sparse one with a zero was read past its buffer, which holds its nonzero values only)
        assert(isequal(parallelReadTiff(f, sparse([2 3])), vol(:,:,2:3)), 'zrange tile%d: sparse range', tile);
        bad = {[3 2], [5 2], [0 2], [1 7], [6 7], [1.5 2], [2 NaN], [1 Inf], [1 2 3], 3, 'ab', ...
               sparse([0 2]), sparse([2 0]), sparse([0 0]), [1 2i], [], [true true]};
        for r = 1:numel(bad)
            assert(throws(@() parallelReadTiff(f, bad{r})), 'zrange tile%d: range %d was read', tile, r);
        end
        delete(f);
    end

    % 3. A ragged tiled volume, so the padded edge tiles are exercised.
    ragged = makeData([70 90 2], 'uint16');
    for tile = [16 64]
        f = fullfile(tmp, sprintf('ragged_%d.tif', tile));
        parallelWriteTiff(f, ragged, 'w', 'zstd', tile);
        tw = tileWidthOf(f);
        if tw >= 0
            assert(tw == tile, 'ragged tile%d: TileWidth %d', tile, tw);
        end
        assert(isequal(parallelReadTiff(f), ragged), 'ragged tile%d: data mismatch', tile);
        delete(f);
    end

    % Compression names in any case; unknown ones are refused, and no file is
    % left (they were written as LZW, and so were 'ZSTD' and 'NONE')
    vol = makeData([40 50 3], 'uint16');
    for c = {'lzw', 'zstd', 'none'}
        ref = fullfile(tmp, ['cn_' c{1} '.tif']);
        parallelWriteTiff(ref, vol, 'w', c{1});
        f = fullfile(tmp, 'cn_upper.tif');
        parallelWriteTiff(f, vol, 'w', upper(c{1}));
        assert(isequal(bytesOf(ref), bytesOf(f)), 'compression %s: the upper-case name wrote another file', c{1});
        delete(f); delete(ref);
    end
    for c = {'jpeg', 'deflate', 'lzw2'}
        f = fullfile(tmp, 'cn_bad.tif');
        assert(throws(@() parallelWriteTiff(f, vol, 'w', c{1})), 'compression %s was accepted', c{1});
        assert(~isfile(f), 'compression %s left a file', c{1});
    end

    % 4. An invalid tile size must be rejected rather than silently accepted.
    threw = false;
    try
        parallelWriteTiff(fullfile(tmp, 'bad.tif'), makeData([32 32], 'uint16'), 'w', 'lzw', 100);
    catch
        threw = true;
    end
    assert(threw, 'a tile size that is not a multiple of 16 was accepted');

    % 5. ImageJ-format files (single IFD + contiguous slices): RGB sample
    %    scaling, z-range start offset, and byte-order handling in the ImageJ
    %    fast path. ImageJ writes big-endian; other programs write little-endian.
    ijcases = { ...
        'ij_rgb',    makeData([24 40 3 5], 'uint8'),  'l'; ...
        'ij_g16_le', makeData([24 40 4],   'uint16'), 'l'; ...
        'ij_g16_be', makeData([24 40 4],   'uint16'), 'b'};
    for ci = 1:size(ijcases, 1)
        [name, arr, bo] = ijcases{ci, :};
        f = fullfile(tmp, [name '.tif']);
        writeImageJTiff(f, arr, bo);

        im = parallelReadTiff(f);
        assert(strcmp(class(im), class(arr)), 'imagej %s: class %s', name, class(im));
        assert(isequal(size(im), size(arr)),  'imagej %s: size %s', name, mat2str(size(im)));
        assert(isequal(im, arr),              'imagej %s: data mismatch', name);

        sub = parallelReadTiff(f, [2 3]);     % 1-indexed, inclusive
        dims = getImageSizeMex(f);
        if ndims(arr) == 4
            assert(isequal(sub, arr(:,:,:,2:3)), 'imagej %s: z-range', name);
            assert(isequal(double(dims), [24 40 5 3]), 'imagej %s: getImageSizeMex %s', name, mat2str(dims));
        else
            assert(isequal(sub, arr(:,:,2:3)), 'imagej %s: z-range', name);
            assert(isequal(double(dims), [24 40 4]), 'imagej %s: getImageSizeMex %s', name, mat2str(dims));
        end
        delete(f);
        fprintf('PASS  imagej %s\n', name);
    end

    %    getImageSizeMex's z is the slices parallelReadTiff reads: an ImageJ
    %    description's images= count only for a stack the ImageJ reader reads
    %    (one uncompressed, untiled directory), the directories otherwise (a
    %    tiled directory with images= reported that count, and read one slice).
    dz = makeData([30 40 4], 'uint16');
    dcases = { ...
        'dirs',    3, 'None',    0; ...
        'lzw',     1, 'LZW',     0; ...
        'lzw dirs', 4, 'LZW',    0; ...
        'tiled',   1, 'None',    16; ...
        'tiled dirs', 2, 'None', 16};
    for ci = 1:size(dcases, 1)
        [name, n, comp, tile] = dcases{ci, :};
        f = fullfile(tmp, 'described.tif');
        writeDescribedTiff(f, dz(:, :, 1:n), sprintf('ImageJ=1.11a\nimages=7\nslices=7\n'), comp, tile);
        im = parallelReadTiff(f);
        dims = getImageSizeMex(f);
        assert(isequal(im, dz(:, :, 1:n)), 'ImageJ description, %s: read %s', name, mat2str(size(im)));
        assert(isequal(double(dims), [30 40 n]), 'ImageJ description, %s: getImageSizeMex %s, %d slices read', ...
               name, mat2str(dims), size(im, 3));
        delete(f);
        fprintf('PASS  ImageJ description, %s\n', name);
    end
    % (planar RGB, one uncompressed directory: not a stack the ImageJ reader
    % reads, so 1 slice)
    f = fullfile(tmp, 'described_planar.tif');
    pz = makeData([24 40 3 1], 'uint16');
    writePlanarTiff(f, pz, 'None', 0, sprintf('ImageJ=1.11a\nimages=7\nslices=7\n'));
    im = parallelReadTiff(f);
    dims = getImageSizeMex(f);
    assert(isequal(im, pz), 'ImageJ description, planar: read %s', mat2str(size(im)));
    assert(isequal(double(dims), [24 40 1 3]), 'ImageJ description, planar: getImageSizeMex %s', mat2str(dims));
    delete(f);
    fprintf('PASS  ImageJ description, planar\n');

    % 6. RGB and RGBA writes: 4D (y, x, c, z) data is color, and so is 3D
    %    (y, x, c) data when the sixth argument is true. They read back as
    %    written, getImageSizeMex reports [y x z c], and MATLAB's own reader
    %    sees an RGB image with straight (unassociated) alpha for RGBA.
    rgbTypes = {'uint8', 'uint16', 'single'};
    for k = 1:numel(rgbTypes)
        t = rgbTypes{k};
        for spp = [3 4]
            for ci = 1:numel(comps)
                for tile = tiles
                    for nz = [2 1]
                        data = makeData([24 40 spp nz], t);
                        tag = sprintf('rgb %s/spp%d/%s/tile%d/z%d', t, spp, comps{ci}, tile, nz);
                        f = fullfile(tmp, sprintf('rgb_%s_%d_%s_%d_%d.tif', t, spp, comps{ci}, tile, nz));
                        if nz > 1
                            parallelWriteTiff(f, data, 'w', comps{ci}, tile);
                        else
                            parallelWriteTiff(f, data, 'w', comps{ci}, tile, true);
                        end
                        back = parallelReadTiff(f);
                        assert(isa(back, t) && isequal(back, data), '%s: read back', tag);
                        dims = getImageSizeMex(f);
                        assert(isequal(double(dims), [24 40 nz spp]), '%s: getImageSizeMex %s', tag, mat2str(dims));
                        info = imfinfo(f);
                        assert(strcmp(info(1).PhotometricInterpretation, 'RGB') && info(1).SamplesPerPixel == spp ...
                               && strcmp(info(1).PlanarConfiguration, 'Chunky'), '%s: imfinfo', tag);
                        if spp == 4
                            assert(isequal(info(1).ExtraSamples, 2), '%s: ExtraSamples %s', tag, mat2str(info(1).ExtraSamples));
                        end
                        % MATLAB's reader has no zstd.
                        if strcmp(t, 'uint8') && ~strcmp(comps{ci}, 'zstd')
                            assert(isequal(imread(f, nz), data(:,:,:,nz)), '%s: imread', tag);
                        end
                        delete(f);
                        nchecked = nchecked + 1;
                    end
                end
            end
        end
        fprintf('PASS  rgb %s\n', t);
    end
    % Without the sixth argument, 3D data is still a grayscale stack.
    f = fullfile(tmp, 'gray3.tif');
    g = makeData([24 40 3], 'uint16');
    parallelWriteTiff(f, g);
    assert(isequal(parallelReadTiff(f), g) && isequal(double(getImageSizeMex(f)), [24 40 3]), ...
           'a 3-slice stack was not written as grayscale');
    delete(f);
    % Color data other than RGB or RGBA is refused.
    f = fullfile(tmp, 'bad_rgb.tif');
    assert(throws(@() parallelWriteTiff(f, makeData([8 8 2 2], 'uint8'))), '4D data with 2 samples was accepted');
    assert(throws(@() parallelWriteTiff(f, makeData([8 8 5], 'uint8'), 'w', 'lzw', 0, true)), '5 samples were written as color');
    assert(throws(@() parallelWriteTiff(f, makeData([8 8], 'uint8'), 'w', 'lzw', 0, true)), '2D data was written as color');

    % 7. Planar color (PlanarConfiguration Separate): each color stored as its
    %    own image. MATLAB's Tiff class writes the fixtures, as strips and
    %    tiles, 2D and 3D; they read like chunky color, (y, x, c, z).
    pcases = { ...
        'uint8',  3, 'LZW',          0, 3; ...
        'uint16', 4, 'None',         0, 2; ...
        'single', 3, 'AdobeDeflate', 16, 3; ...
        'uint16', 3, 'PackBits',     0, 1};
    for ci = 1:size(pcases, 1)
        [t, spp, comp, tile, nz] = pcases{ci, :};
        data = makeData([24 40 spp nz], t);
        tag = sprintf('planar %s/spp%d/%s/tile%d/z%d', t, spp, comp, tile, nz);
        f = fullfile(tmp, sprintf('planar_%d.tif', ci));
        writePlanarTiff(f, data, comp, tile);
        info = imfinfo(f);
        assert(strcmp(info(1).PlanarConfiguration, 'Planar'), '%s: fixture is not planar', tag);
        assert(isequal(parallelReadTiff(f), data), '%s: full read', tag);
        if nz > 2
            assert(isequal(parallelReadTiff(f, [2 3]), data(:,:,:,2:3)), '%s: z-range', tag);
        end
        assert(isequal(double(getImageSizeMex(f)), [24 40 nz spp]), '%s: getImageSizeMex', tag);
        delete(f);
    end
    fprintf('PASS  planar\n');

    % 8. Unreadable and damaged files raise MATLAB errors instead of crashing
    %    MATLAB.
    missing = fullfile(tmp, 'missing.tif');
    assert(throws(@() parallelReadTiff(missing)), 'missing file: parallelReadTiff did not error');
    assert(throws(@() getImageSizeMex(missing)), 'missing file: getImageSizeMex did not error');

    % A stack whose list of directories breaks off was read as the slices up to
    % there: a read of every slice and getImageSizeMex with one output must
    % error, and the slices there are read with a range.
    vol = uint16(reshape(mod(0:24*40*20-1, 65536), [24 40 20]));
    f = fullfile(tmp, 'cut_short.tif');
    parallelWriteTiff(f, vol, 'wc', 'lzw');
    [sz, whole] = getImageSizeMex(f);
    assert(isequal(double(sz), [24 40 20]) && whole, 'whole stack: [sz, whole]');
    for left = [13 19]
        parallelWriteTiff(f, vol, 'wc', 'lzw');
        info = imfinfo(f);
        fid = fopen(f, 'r+');
        if left == 13
            fseek(fid, info(14).Offset, 'bof');
            fwrite(fid, [0 0], 'uint8');              % directory 14 (of 1 to 20) of no entries
        else
            fseek(fid, 2, 'bof');                     % the last directory without its strip offsets
            big = fread(fid, 1, 'uint16', 0, 'l') == 43;   % (BigTIFF: longer counts and entries)
            fseek(fid, info(20).Offset, 'bof');
            n = fread(fid, 1, 'uint16', 0, 'l');
            done = false;
            for i = 0:n-1
                fseek(fid, info(20).Offset + 2 + 6*big + (12 + 8*big)*i, 'bof');
                if fread(fid, 1, 'uint16', 0, 'l') == 273
                    fseek(fid, -2, 'cof');
                    fwrite(fid, 65000, 'uint16', 0, 'l');
                    done = true;
                end
            end
            assert(done, 'no strip offsets found');
        end
        fclose(fid);
        said = {'', ''};
        fns = {@() parallelReadTiff(f), @() getImageSizeMex(f)};
        for i = 1:2
            try
                fns{i}();
            catch e
                said{i} = [e.identifier ' ' e.message];
            end
            assert(startsWith(said{i}, 'tiff:cutShort ') && contains(said{i}, sprintf('only its first %d slices can be read', left)), 'cut short: %s', said{i});
        end
        assert(contains(said{1}, sprintf('Pass the range [1 %d] to read those', left)), 'cut short: %s', said{1});
        [sz, whole] = getImageSizeMex(f);
        assert(isequal(double(sz), [24 40 left]) && ~whole, 'cut short: [sz, whole]');
        assert(isequal(parallelReadTiff(f, [1 left]), vol(:,:,1:left)), 'cut short: the slices there are');
        assert(throws(@() parallelReadTiff(f, [left left+1])), 'cut short: a range past the break did not error');
    end
    delete(f);

    % Damage one LZW strip of slice 3. Reading it must error, as a full read and
    % as a single slice, while the undamaged slices still read correctly.
    rng(97531);
    vol = uint16(randi([0 65535], [48 64 4]));
    f = fullfile(tmp, 'corrupt.tif');
    parallelWriteTiff(f, vol, 'w', 'lzw');
    info = imfinfo(f);
    off = double(info(3).StripOffsets(1));
    cnt = double(info(3).StripByteCounts(1));
    fid = fopen(f, 'r+');
    fseek(fid, off + floor(cnt/4), 'bof');
    fwrite(fid, repmat(uint8(255), 1, min(256, floor(cnt/2))), 'uint8');
    fclose(fid);
    assert(throws(@() parallelReadTiff(f)), 'corrupt strip: full read did not error');
    assert(throws(@() parallelReadTiff(f, [3 3])), 'corrupt strip: damaged slice did not error');
    assert(isequal(parallelReadTiff(f, [1 2]), vol(:,:,1:2)), 'corrupt strip: undamaged slices');
    delete(f);

    % Writes that cannot succeed must error instead of reporting success.
    blocker = fullfile(tmp, 'not_a_folder.txt');
    fid = fopen(blocker, 'w');
    fwrite(fid, 'x');
    fclose(fid);
    assert(throws(@() parallelWriteTiff(fullfile(blocker, 'sub', 'out.tif'), vol)), 'write below a regular file did not error');
    delete(blocker);
    if isunix && ~ismac
        assert(throws(@() parallelWriteTiff('/dev/full', vol, 'w', 'none')), 'write to /dev/full did not error');
    end
    fprintf('PASS  damaged files\n');

    % 9. On Linux and macOS a leading ~ or ~name is that home folder, and
    %    nothing else in a path is expanded: a path with a ~ anywhere was
    %    expanded as a shell word, which cut it at spaces, crashed MATLAB on
    %    parentheses, and ran commands in $(...) and backquotes.
    vol = makeData([24 40 3], 'uint16');
    ran = fullfile(tmp, 'tilde_ran');
    names = {'til~de (x)', 'run~2 copy', 'a~b $HOME `id`', '~c'};
    if isunix
        names = [names, {['a~b $(touch ' ran ')'], ['x~y `touch ' ran '`']}];
    end
    for k = 1:numel(names)
        f = fullfile(tmp, names{k}, 'a.tif');
        parallelWriteTiff(f, vol);
        assert(isfile(f), 'tilde: "%s" was not written where it names', names{k});
        assert(isequal(parallelReadTiff(f), vol), 'tilde: "%s" read back wrong', names{k});
        assert(isequal(getImageSizeMex(f), size(vol)), 'tilde: "%s" size', names{k});
        delete(f);
        nchecked = nchecked + 1;
    end
    assert(~isfile(ran), 'tilde: a command in a path ran');
    if isunix
        % ~/... is in $HOME
        home0 = getenv('HOME');
        home1 = fullfile(tmp, 'home');
        mkdir(home1);
        setenv('HOME', home1);
        restoreHome = onCleanup(@() setenv('HOME', home0));
        parallelWriteTiff('~/sub dir/b.tif', vol);
        assert(isfile(fullfile(home1, 'sub dir', 'b.tif')), 'tilde: ~/ was not $HOME');
        assert(isequal(parallelReadTiff('~/sub dir/b.tif'), vol), 'tilde: read from ~/');
        assert(isequal(getImageSizeMex('~/sub dir/b.tif'), size(vol)), 'tilde: size from ~/');
        clear restoreHome
        nchecked = nchecked + 1;
    end
    fprintf('PASS  tilde paths\n');

    % 10. Folders named in other scripts: paths are UTF-8 (on Windows the files
    %     were opened in the ANSI code page): written where named, as MATLAB
    %     sees them, and read whole and by range, and their size.
    for nm = {['caf' char(233) ' ' char(181) 'm'], char([26085 26412])}
        f = fullfile(tmp, nm{1}, 'a.tif');
        parallelWriteTiff(f, vol, 'w', 'zstd');
        assert(isfile(f), 'utf8: "%s" was not written where named', nm{1});
        assert(isequal(parallelReadTiff(f), vol), 'utf8: "%s" read back wrong', nm{1});
        assert(isequal(parallelReadTiff(f, [2 3]), vol(:,:,2:3)), 'utf8: "%s" range', nm{1});
        assert(isequal(getImageSizeMex(f), size(vol)), 'utf8: "%s" size', nm{1});
        delete(f);
        nchecked = nchecked + 1;
    end
    fprintf('PASS  paths in other scripts\n');

    % 10b. Slices added (mode 'a') to files that imwrite wrote, which are
    %     classic TIFFs: imread, imfinfo and parallelReadTiff find the old and
    %     the new slices. An append took the file for a BigTIFF and wrote over
    %     its first slice. Slices of 16 bits are not added to a big-endian
    %     file, nor to an ImageJ stack with one directory: an error, the file
    %     as it was.
    for t = {'uint8', 'uint16'}
        for c = {'none', 'lzw'}
            tag = sprintf('append to imwrite''s %s %s', t{1}, c{1});
            f = fullfile(tmp, 'ap.tif');
            data = makeData([24 40 5], t{1});
            for s = 1:3
                if s == 1, wm = 'overwrite'; else, wm = 'append'; end
                imwrite(data(:, :, s), f, 'WriteMode', wm, 'Compression', c{1});
            end
            parallelWriteTiff(f, data(:, :, 4:5), 'a', c{1});
            b = bytesOf(f);
            assert(isequal(b(1:4)', uint8([73 73 42 0])), '%s: no longer a classic TIFF', tag);
            assert(numel(imfinfo(f)) == 5, '%s: %d slices', tag, numel(imfinfo(f)));
            for s = 1:5
                assert(isequal(imread(f, s), data(:, :, s)), '%s: imread slice %d', tag, s);
            end
            assert(isequal(parallelReadTiff(f), data), '%s: data mismatch', tag);
            assert(isequal(getImageSizeMex(f), [24 40 5]), '%s: getImageSizeMex', tag);
            delete(f);
            nchecked = nchecked + 1;
        end
    end
    for bo = {'b', 'l'}
        f = fullfile(tmp, 'ij.tif');
        writeImageJTiff(f, makeData([24 40 3], 'uint16'), bo{1}, 3);
        b = bytesOf(f);
        assert(throws(@() parallelWriteTiff(f, makeData([24 40 2], 'uint16'), 'a')), 'append to an ImageJ stack (%s): no error', bo{1});
        try, parallelWriteTiff(f, makeData([24 40 2], 'uint16'), 'a'); catch err, end
        reason = {'ImageJ stack of 3 slices', 'other byte order'};
        assert(contains(err.message, reason{1 + (bo{1} == 'b')}) && contains(err.message, 'The file is unchanged'), ...
               'append to an ImageJ stack (%s): the error does not say why: %s', bo{1}, err.message);
        assert(isequal(bytesOf(f), b), 'append to an ImageJ stack (%s): the file changed', bo{1});
        delete(f);
        nchecked = nchecked + 1;
    end
    fprintf('PASS  slices added to other programs'' files\n');

    % 10c. Files of MATLAB's own Tiff object, whose last strip in a slice has
    %     fewer rows than the others and is stored with all of theirs
    lastStrips = {};
    comp = {'deflate', 8; 'lzw', 5; 'none', 1};
    for c = 1:size(comp, 1)
        for rows = [90 41 79 40]
            f = fullfile(tmp, sprintf('last_%s_%d.tif', comp{c, 1}, rows));
            data = makeData([rows 50 3], 'uint16');
            writeTiffObject(f, data, 40, comp{c, 2});
            tag = sprintf('Tiff object: %s, %d rows', comp{c, 1}, rows);
            assert(isequal(parallelReadTiff(f), data), '%s: data mismatch', tag);
            assert(isequal(parallelReadTiff(f, [2 3]), data(:, :, 2:3)), '%s: range', tag);
            lastStrips(end + 1, :) = {f, data, tag}; %#ok<AGROW>
            nchecked = nchecked + 1;
        end
    end
    fprintf('PASS  files of MATLAB''s Tiff object\n');

    % 11. GPU reads (parallelReadTiffGPU, where it was built, MATLAB has a GPU
    %     it can use and nvCOMP is found): gpuArrays of what parallelReadTiff
    %     reads, for every class and codec, ranges, color and ImageJ stacks in
    %     both byte orders; a range past the end refused
    canGpu = false;
    if exist('parallelReadTiffGPU', 'file') == 3
        try
            canGpu = gpuDeviceCount > 0;
        catch
        end
    end
    gpuWhy = 'no parallelReadTiffGPU, or no GPU';
    if canGpu
        f = fullfile(tmp, 'gpu_probe.tif');
        parallelWriteTiff(f, makeData([8 8 2], 'uint16'), 'w', 'zstd');
        try
            parallelReadTiffGPU(f);
        catch me
            canGpu = false;
            gpuWhy = me.message;
        end
        delete(f);
    end
    if canGpu
        for k = 1:numel(types)
            for c = 1:numel(comps)
                f = fullfile(tmp, sprintf('gpu_%s_%s.tif', types{k}, comps{c}));
                d = makeData([37 50 5], types{k});
                parallelWriteTiff(f, d, 'w', comps{c});
                g = parallelReadTiffGPU(f);
                assert(isa(g, 'gpuArray') && isequal(gather(g), parallelReadTiff(f)), 'gpu: %s %s', types{k}, comps{c});
                assert(isequal(gather(parallelReadTiffGPU(f, [2 4])), parallelReadTiff(f, [2 4])), 'gpu: %s %s range', types{k}, comps{c});
                delete(f);
                nchecked = nchecked + 1;
            end
        end
        f = fullfile(tmp, 'gpu_rgb.tif');
        parallelWriteTiff(f, makeData([24 40 3 4], 'uint16'), 'w', 'lzw');
        assert(isequal(gather(parallelReadTiffGPU(f)), parallelReadTiff(f)), 'gpu: rgb');
        for bo = {'l', 'b'}
            f = fullfile(tmp, ['gpu_ij_' bo{1} '.tif']);
            writeImageJTiff(f, makeData([24 40 5], 'uint16'), bo{1});
            assert(isequal(gather(parallelReadTiffGPU(f)), parallelReadTiff(f)), 'gpu: imagej %s', bo{1});
            assert(isequal(gather(parallelReadTiffGPU(f, [2 3])), parallelReadTiff(f, [2 3])), 'gpu: imagej %s range', bo{1});
        end
        for k = 1:size(lastStrips, 1)
            assert(isequal(gather(parallelReadTiffGPU(lastStrips{k, 1})), lastStrips{k, 2}), 'gpu: %s', lastStrips{k, 3});
        end
        assert(throws(@() parallelReadTiffGPU(f, [1 9])), 'gpu: a range past the end was accepted');
        % (an ImageJ stack claiming 2^40 slices: the reader's error, before a gpuArray of that size is made)
        fj = fullfile(tmp, 'gpu_ij_claims.tif');
        writeImageJTiff(fj, makeData([24 40 2], 'uint16'), 'l', 2^40);
        id = ''; msg = '';
        try
            parallelReadTiffGPU(fj);
        catch me
            id = me.identifier; msg = me.message;
        end
        assert(strcmp(id, 'tiff:tiffError') && contains(msg, 'ends before its image data does'), 'gpu: an ImageJ stack claiming 2^40 slices gave %s: %s', id, msg);
        delete(fj);
        % (with nvCOMP turned off, the zstd and deflate reads above gave the warning tiff:noNvcomp, once in the session)
        warned = isappdata(0, 'cpptiffNoNvcompWarned');
        if strcmp(getenv('CPPTIFF_NVCOMP'), '0')
            assert(warned, 'gpu: no tiff:noNvcomp warning with CPPTIFF_NVCOMP=0');
        end
        fprintf('GPU reads: tiff:noNvcomp warning given: %d\n', warned);
        % (a failure of the GPU path, a strict read with nvCOMP turned off, is tiff:gpuError, its text starting with
        % "GPU: "; a damaged file's is not)
        fz = fullfile(tmp, 'gpu_kinds.tif');
        if strcmp(getenv('CPPTIFF_NVCOMP'), '0')
            parallelWriteTiff(fz, makeData([16 16 2], 'uint16'), 'w', 'zstd');
            setenv('CPPTIFF_GPU_STRICT', '1');
            id = ''; msg = '';
            try
                parallelReadTiffGPU(fz);
            catch me
                id = me.identifier; msg = me.message;
            end
            setenv('CPPTIFF_GPU_STRICT', '');
            assert(strcmp(id, 'tiff:gpuError') && strncmp(msg, 'GPU: ', 5), 'gpu: a strict read without nvCOMP gave %s: %s', id, msg);
        end
        parallelWriteTiff(fz, makeData([64 64 4], 'uint16'), 'w', 'lzw');
        b = bytesOf(fz);
        fid = fopen(fz, 'w'); fwrite(fid, b(1:floor(end/2)), 'uint8'); fclose(fid);
        id = '';
        try
            parallelReadTiffGPU(fz);
        catch me
            id = me.identifier;
        end
        assert(~isempty(id) && ~strcmp(id, 'tiff:gpuError'), 'gpu: a damaged file gave %s', id);
        delete(fz);
        nchecked = nchecked + 3;
        fprintf('PASS  GPU reads\n');
    else
        fprintf('GPU reads skipped: %s\n', gpuWhy);
    end

    % 12. GPU writes (parallelWriteTiffGPU, where it was built and GPU reads
    %     run): gpuArrays written as parallelWriteTiff writes the same data, for
    %     every class and codec (LZW and uncompressed files the same bytes, zstd
    %     ones the same values), color, a single image, slices added (mode 'a')
    %     and a tiled write; host data refused
    if canGpu && exist('parallelWriteTiffGPU', 'file') == 3
        fg = fullfile(tmp, 'gpuw_gpu.tif');
        fc = fullfile(tmp, 'gpuw_cpu.tif');
        for k = 1:numel(types)
            for c = 1:numel(comps)
                d = makeData([37 50 5], types{k});
                parallelWriteTiffGPU(fg, gpuArray(d), 'w', comps{c});
                parallelWriteTiff(fc, d, 'w', comps{c});
                assert(isequal(parallelReadTiff(fg), d), 'gpu write: %s %s', types{k}, comps{c});
                if ~strcmp(comps{c}, 'zstd')
                    assert(isequal(bytesOf(fg), bytesOf(fc)), 'gpu write: %s %s is not parallelWriteTiff''s file', types{k}, comps{c});
                end
                nchecked = nchecked + 1;
            end
        end
        d = makeData([24 40 3 4], 'uint16');
        parallelWriteTiffGPU(fg, gpuArray(d), 'w', 'zstd');
        assert(isequal(parallelReadTiff(fg), d), 'gpu write: rgb');
        d = makeData([24 40 4], 'uint8');
        parallelWriteTiffGPU(fg, gpuArray(d), 'w', 'lzw', 0, true);
        parallelWriteTiff(fc, d, 'w', 'lzw', 0, true);
        assert(isequal(bytesOf(fg), bytesOf(fc)), 'gpu write: rgba image');
        d = makeData([30 20], 'single');
        parallelWriteTiffGPU(fg, gpuArray(d), 'w', 'zstd');
        assert(isequal(parallelReadTiff(fg), d), 'gpu write: one image');
        d = makeData([30 20 6], 'uint16');
        parallelWriteTiffGPU(fg, gpuArray(d(:, :, 1:3)), 'w', 'lzw');
        parallelWriteTiffGPU(fg, gpuArray(d(:, :, 4:6)), 'a', 'lzw');
        parallelWriteTiff(fc, d(:, :, 1:3), 'w', 'lzw');
        parallelWriteTiff(fc, d(:, :, 4:6), 'a', 'lzw');
        assert(isequal(bytesOf(fg), bytesOf(fc)) && isequal(parallelReadTiff(fg), d), 'gpu write: mode a');
        parallelWriteTiffGPU(fg, gpuArray(d), 'w', 'lzw', 32);
        parallelWriteTiff(fc, d, 'w', 'lzw', 32);
        assert(isequal(bytesOf(fg), bytesOf(fc)), 'gpu write: tiled');
        assert(throws(@() parallelWriteTiffGPU(fg, d)), 'gpu write: host data was accepted');
        % (sparse gpuArrays, whose buffer holds their nonzero values only, refused with no folder or file made)
        sp = gpuArray(sparse([1 5], [2 7], [3 4], 24, 40));
        id = errorOf(@() parallelWriteTiffGPU(fNew, sp));
        made = exist(dNew, 'dir') ~= 0;
        rmdirQuiet(dNew);
        assert(strcmp(id, 'tiff:dataTypeError') && ~made, 'gpu write: sparse data gave "%s", folder made: %d', id, made);
        assert(contains(messageOf(@() parallelWriteTiffGPU(fNew, gpuArray(complex(d)))), 'real(data)') && ~exist(dNew, 'dir'), 'gpu write: complex data');
        for t = {NaN, Inf, 16.5, [16 32], sparse([0 16])}
            assert(throws(@() parallelWriteTiffGPU(fg, gpuArray(d), 'w', 'lzw', t{1})), 'gpu write: a bad tile size was taken');
        end
        assert(throws(@() parallelWriteTiffGPU(fNew, gpuArray(d), 'x')) && ~exist(dNew, 'dir'), 'gpu write: an unknown mode was taken, or left a folder');
        assert(throws(@() parallelReadTiffGPU(fg, sparse([0 2]))), 'gpu read: a sparse range with a zero was read');
        % (a slice of another type, and 16-bit floats: the errors that name them, as from parallelReadTiff)
        q = makeData([24 40 5], 'uint16');
        parallelWriteTiff(fg, q);
        setSampleFormat(fg, 5, 3);
        msg = messageOf(@() parallelReadTiffGPU(fg));
        assert(contains(msg, 'Directory 4 holds samples of another type') && contains(msg, 'counted from 0'), 'gpu read: an odd slice: "%s"', msg);
        parallelWriteTiff(fg, q);
        setSampleFormat(fg, 1:5, 3);
        msg = messageOf(@() parallelReadTiffGPU(fg));
        assert(contains(msg, '16-bit floating-point'), 'gpu read: 16-bit floats: "%s"', msg);
        % (text as the CPU functions take it)
        parallelWriteTiffGPU(string(fg), gpuArray(d), "w", "lzw");
        assert(isequal(gather(parallelReadTiffGPU(string(fg))), d), 'gpu: string arguments');
        for t = {5, [], {'w'}, ["w" "w"], ["w"; "w"], strings(0), string(NaN), feval('missing'), ['w '; 'lz']}
            fns = {@() parallelWriteTiffGPU(fg, gpuArray(d), t{1}), @() parallelWriteTiffGPU(fg, gpuArray(d), 'w', t{1}), ...
                   @() parallelWriteTiffGPU(t{1}, gpuArray(d)), @() parallelReadTiffGPU(t{1})};
            for k = 1:numel(fns)
                assert(throws(fns{k}), 'gpu text argument %d of class %s was taken', k, class(t{1}));
            end
        end
        % reset(gpuDevice), which frees every GPU allocation (the buffers GPU reads and writes keep too), and clear of
        % the MEX files, which frees those buffers: the reads and writes after them are right
        d = makeData([64 48 5], 'uint16');
        parallelWriteTiffGPU(fg, gpuArray(d), 'w', 'zstd');
        reset(gpuDevice);
        assert(isequal(gather(parallelReadTiffGPU(fg)), d), 'gpu: read after reset(gpuDevice)');
        parallelWriteTiffGPU(fg, gpuArray(d), 'w', 'lzw');
        assert(isequal(parallelReadTiff(fg), d), 'gpu write: after reset(gpuDevice)');
        clear parallelReadTiffGPU parallelWriteTiffGPU
        assert(isequal(gather(parallelReadTiffGPU(fg)), d), 'gpu: read after clear');
        parallelWriteTiffGPU(fg, gpuArray(d), 'w', 'zstd');
        assert(isequal(parallelReadTiff(fg), d), 'gpu write: after clear');
        delete(fg);
        delete(fc);
        nchecked = nchecked + 5;
        fprintf('PASS  GPU writes\n');
    elseif canGpu
        fprintf('GPU writes skipped: no parallelWriteTiffGPU\n');
    else
        fprintf('GPU writes skipped: %s\n', gpuWhy);
    end

    fprintf('MATLAB tests PASSED (%d round trips)\n', nchecked);
end


function writeTiffObject(f, data, rps, comp)
% data (y, x, z) by MATLAB's Tiff object, which stores all of a strip's rows in
% every strip
    t = Tiff(f, 'w');
    for z = 1:size(data, 3)
        tags = struct('ImageLength', size(data, 1), 'ImageWidth', size(data, 2), 'BitsPerSample', 16, 'SamplesPerPixel', 1, ...
                      'RowsPerStrip', rps, 'Compression', comp, 'Photometric', 1, 'PlanarConfiguration', 1);
        setTag(t, tags);
        write(t, data(:, :, z));
        if z < size(data, 3), writeDirectory(t); end
    end
    close(t);
end

function writeImageJTiff(f, arr, byteorder, images)
%WRITEIMAGEJTIFF Minimal single-IFD ImageJ-format TIFF (test fixture).
%   One IFD describes slice 1; every slice's raw data sits contiguous after it
%   and the ImageJ description carries images=Z -- the layout ImageJ's fast
%   save produces, which the library reads through its ImageJ path. The
%   library's writer cannot produce this layout, so the test writes it by
%   hand, mirroring the fixtures in tests/roundtrip.cpp and
%   python/tests/test_python.py. arr is (y,x,z) or (y,x,c,z); byteorder is
%   'l' (little endian) or 'b' (big endian, as ImageJ writes).
    if ndims(arr) == 4
        [y, x, spp, z] = size(arr); perm = [3 2 1 4];   % file order: c, x, y, z
    else
        [y, x, z] = size(arr); spp = 1; perm = [2 1 3]; % file order: x, y, z
    end
    bits = 8 * numel(typecast(cast(0, class(arr)), 'uint8'));
    es = bits / 8;
    % (images: the count the description claims, by default the slices written)
    if nargin < 4, images = z; end
    desc = [sprintf('ImageJ=1.11a\nimages=%d\nslices=%d\n', images, images) char(0)];
    if mod(numel(desc), 2), desc(end+1) = char(0); end

    n = 11;
    auxOff = 8 + 2 + n*12 + 4;
    bpsLen = (spp > 1) * spp * 2;
    descOff = auxOff + bpsLen;
    pixOff = descOff + numel(desc);
    pixOff = pixOff + mod(pixOff, 2);

    if spp == 1, bpsVal = bits; bpsLong = false;
    else,        bpsVal = auxOff; bpsLong = true;  end
    photometric = 1; if spp == 3, photometric = 2; end
    % tag, type (2=ASCII, 3=SHORT, 4=LONG), count, value, value-is-LONG
    ents = { ...
        256, 3, 1,           x,             false; ...  % ImageWidth
        257, 3, 1,           y,             false; ...  % ImageLength
        258, 3, spp,         bpsVal,        bpsLong; ...% BitsPerSample
        259, 3, 1,           1,             false; ...  % Compression: none
        262, 3, 1,           photometric,   false; ...  % Photometric
        270, 2, numel(desc), descOff,       true;  ...  % ImageDescription
        273, 4, 1,           pixOff,        true;  ...  % StripOffsets
        277, 3, 1,           spp,           false; ...  % SamplesPerPixel
        278, 3, 1,           y,             false; ...  % RowsPerStrip
        279, 4, 1,           x*y*spp*es,    true;  ...  % StripByteCounts
        284, 3, 1,           1,             false};     % PlanarConfig: chunky
    fid = fopen(f, 'w', byteorder);
    assert(fid > 0, 'writeImageJTiff: cannot open %s', f);
    if byteorder == 'b', fwrite(fid, 'MM', 'uint8'); else, fwrite(fid, 'II', 'uint8'); end
    fwrite(fid, 42, 'uint16'); fwrite(fid, 8, 'uint32');
    fwrite(fid, n, 'uint16');
    for i = 1:size(ents, 1)
        fwrite(fid, [ents{i,1} ents{i,2}], 'uint16');
        fwrite(fid, ents{i,3}, 'uint32');
        if ents{i,5}
            fwrite(fid, ents{i,4}, 'uint32');
        else
            fwrite(fid, [ents{i,4} 0], 'uint16');   % SHORT sits in the first 2 bytes
        end
    end
    fwrite(fid, 0, 'uint32');                       % no next IFD
    if spp > 1, fwrite(fid, repmat(bits, 1, spp), 'uint16'); end
    fwrite(fid, uint8(desc), 'uint8');
    fwrite(fid, zeros(1, pixOff - ftell(fid), 'uint8'), 'uint8');
    v = permute(arr, perm);
    fwrite(fid, v(:), class(arr));
    fclose(fid);
end


function writePlanarTiff(f, data, compression, tile, desc)
%WRITEPLANARTIFF Planar (separate color planes) RGB/RGBA fixture written with
%   MATLAB's Tiff class: every strip or tile of the first color, then of the
%   next. data is (y, x, c, z); compression is a Tiff.Compression name and
%   tile 0 for 5-row strips; desc, if given, the first directory's
%   ImageDescription. The library's writer only writes chunky color.
    [y, x, spp, z] = size(data);
    t = Tiff(f, 'w');
    closer = onCleanup(@() t.close()); %#ok<NASGU>
    for k = 1:z
        tags = struct();
        tags.ImageLength = y;
        tags.ImageWidth = x;
        tags.Photometric = Tiff.Photometric.RGB;
        tags.BitsPerSample = 8 * numel(typecast(cast(0, class(data)), 'uint8'));
        tags.SamplesPerPixel = spp;
        if isfloat(data)
            tags.SampleFormat = Tiff.SampleFormat.IEEEFP;
        else
            tags.SampleFormat = Tiff.SampleFormat.UInt;
        end
        tags.PlanarConfiguration = Tiff.PlanarConfiguration.Separate;
        tags.Compression = Tiff.Compression.(compression);
        if spp == 4
            tags.ExtraSamples = Tiff.ExtraSamples.UnassociatedAlpha;
        end
        if nargin > 4 && k == 1
            tags.ImageDescription = desc;
        end
        if tile
            tags.TileWidth = tile;
            tags.TileLength = tile;
        else
            tags.RowsPerStrip = 5;
        end
        t.setTag(tags);
        t.write(data(:, :, :, k));
        if k < z
            t.writeDirectory();
        end
    end
end


function writeDescribedTiff(f, data, desc, compression, tile)
%WRITEDESCRIBEDTIFF A uint16 fixture of one directory a slice of data (y, x, z),
%   written with MATLAB's Tiff class, with desc as the first directory's
%   ImageDescription; compression is a Tiff.Compression name and tile 0 for
%   8-row strips: files with an ImageJ description the ImageJ reader does not read.
    [y, x, z] = size(data);
    t = Tiff(f, 'w');
    closer = onCleanup(@() t.close()); %#ok<NASGU>
    for k = 1:z
        tags = struct();
        tags.ImageLength = y;
        tags.ImageWidth = x;
        tags.Photometric = Tiff.Photometric.MinIsBlack;
        tags.BitsPerSample = 16;
        tags.SamplesPerPixel = 1;
        tags.SampleFormat = Tiff.SampleFormat.UInt;
        tags.PlanarConfiguration = Tiff.PlanarConfiguration.Chunky;
        tags.Compression = Tiff.Compression.(compression);
        if k == 1
            tags.ImageDescription = desc;
        end
        if tile
            tags.TileWidth = tile;
            tags.TileLength = tile;
        else
            tags.RowsPerStrip = 8;
        end
        t.setTag(tags);
        t.write(data(:, :, k));
        if k < z
            t.writeDirectory();
        end
    end
end


function b = bytesOf(f)
%BYTESOF The bytes of file f.
    fid = fopen(f, 'r');
    b = fread(fid, Inf, '*uint8');
    fclose(fid);
end

function tf = throws(fn)
%THROWS True if calling fn raises an error.
    tf = false;
    try
        fn();
    catch
        tf = true;
    end
end

function id = errorOf(fn)
%ERROROF The identifier of the error calling fn raises ('none' without one), or '' if it raises none.
    id = '';
    try
        fn();
    catch me
        id = me.identifier;
        if isempty(id), id = 'none'; end
    end
end

function msg = messageOf(fn)
%MESSAGEOF The message of the error calling fn raises, or '' if it raises none.
    msg = '';
    try
        fn();
    catch me
        msg = me.message;
    end
end

function setSampleFormat(f, dirs, value)
%SETSAMPLEFORMAT Set the SampleFormat (tag 339, one SHORT) of directories (1-based) of a file parallelWriteTiff wrote, a BigTIFF.
    b = bytesOf(f);
    at = strfind(b(:)', uint8([83 1 3 0 1 0 0 0 0 0 0 0]));
    b(at(dirs) + 12) = value;
    fid = fopen(f, 'w');
    fwrite(fid, b, 'uint8');
    fclose(fid);
end

function data = makeData(sz, t)
%MAKEDATA Deterministic test data for class t, using the type's extremes.
    n = prod(sz);
    if any(strcmp(t, {'single','double'}))
        data = cast((rand(sz) - 0.5) * 1000, t);
        return;
    end
    lim = double(intmax(t));
    data = cast(reshape(mod(0:n-1, min(lim, 4000)), sz), t);
    data(1) = intmin(t);      % extremes catch sign/width mistakes
    data(2) = intmax(t);
end


function rmdirQuiet(d)
%RMDIRQUIET Best-effort teardown; cleanup trouble must not mask the result.
    try
        rmdir(d, 's');
    catch
    end
end


function tw = tileWidthOf(f)
%TILEWIDTHOF TileWidth of the first directory, 0 if striped, -1 if unreadable.
%   Reads the header directly instead of using the Tiff class: Tiff holds the
%   file open past the call, and Windows then refuses to delete it. Only
%   little-endian files are decoded (every platform cpp-tiff targets is little
%   endian); anything else returns -1 so the caller skips the check.
    tw = -1;
    fid = fopen(f, 'r', 'l');
    if fid < 0
        return;
    end
    try
        tw = readTileWidth(fid);
    catch
        tw = -1;
    end
    fclose(fid);
end


function tw = readTileWidth(fid)
    tw = -1;
    if ~strcmp(fread(fid, 2, '*char')', 'II')
        return;                                  % not little-endian
    end
    magic = fread(fid, 1, 'uint16');
    if magic == 42                               % classic: 12-byte entries
        off = fread(fid, 1, 'uint32');
        if fseek(fid, off, 'bof') ~= 0, return; end
        n = fread(fid, 1, 'uint16'); esz = 12; voff = 9;
    elseif magic == 43                           % BigTIFF: 20-byte entries
        fread(fid, 4, 'uint8');                  % offset size + reserved
        off = fread(fid, 1, 'uint64');
        if fseek(fid, off, 'bof') ~= 0, return; end
        n = fread(fid, 1, 'uint64'); esz = 20; voff = 13;
    else
        return;
    end
    if isempty(n) || n > 4096
        return;
    end
    tw = 0;                                      % no tile tag => striped
    for i = 1:n
        e = fread(fid, esz, '*uint8')';
        if numel(e) < esz
            tw = -1; return;
        end
        if double(e(1)) + 256*double(e(2)) == 322      % TIFFTAG_TILEWIDTH
            tw = double(e(voff)) + 256*double(e(voff+1));
            return;
        end
    end
end
