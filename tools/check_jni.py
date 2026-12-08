"""Fails when a Kotlin `external fun` has no matching JNI symbol in app/src/main/cpp/jni.cpp
(a mismatch compiles fine but crashes the app at the first call)."""
import glob, re, sys

symbols = set(re.findall(r'Java_(\w+?)_(native\w+)\(', open('app/src/main/cpp/jni.cpp').read()))
missing = []
for path in glob.glob('app/src/main/java/**/*.kt', recursive=True):
    source = open(path).read()
    if 'external fun' not in source:
        continue
    package = re.search(r'^package ([\w.]+)', source, re.M).group(1).replace('.', '_')
    owner = re.search(r'^(?:class|object) (\w+)', source, re.M).group(1)
    for name in re.findall(r'external fun (native\w+)', source):
        if (f'{package}_{owner}', name) not in symbols:
            missing.append(f'{path}: {owner}.{name}')
if missing:
    print('No JNI implementation for:\n  ' + '\n  '.join(missing))
    sys.exit(1)
print('JNI symbols OK')
