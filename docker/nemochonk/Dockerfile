# maya-nemochonk for NVIDIA GPUs. Build from the repository's root:
#   docker build -f docker/nemochonk/Dockerfile -t maya-nemochonk .
# Another card: --build-arg ARCHS=<CMAKE_CUDA_ARCHITECTURES> (86 = RTX 30 series).
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:435220c0fef35cbf712e11999f8670a83835ef3cdd18564e5e8122f83078c88c AS build
ARG ARCHS=86
ARG NC_VERSION=nemochonk-fast
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends cmake ninja-build python3 >/dev/null
COPY . /src
RUN cmake -S /src -B /b -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DMAYA_NEMOCHONK_ONLY=ON -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${ARCHS}" \
      -DMAYA_BUILD_TESTS=OFF -DNC_VERSION="${NC_VERSION}" \
 && cmake --build /b -j"$(nproc)" --target maya-nemochonk
RUN mkdir -p /out/lib && cp /b/maya-nemochonk /out/ \
 && ldd /out/maya-nemochonk | awk '/=> \/usr\/local\/cuda/ {print $3}' | sort -u | xargs -r -I{} cp -L {} /out/lib/

FROM ubuntu:24.04@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      ca-certificates python3 python3-venv >/dev/null && rm -rf /var/lib/apt/lists/*
COPY --from=build /src /opt/maya
RUN rm -rf /opt/maya/.git /opt/maya/src /opt/maya/tests /opt/maya/bench /opt/maya/ref /opt/maya/third_party/wheels \
 && python3 -m venv /opt/maya/.venv && /opt/maya/.venv/bin/pip install -q --no-cache-dir \
      numpy jinja2 regex pyyaml tqdm requests pillow psutil 'jsonschema>=4.18,<5'
COPY --from=build /src/src/nemochonk/LICENSE /opt/maya/LICENSE.nemochonk
COPY --from=build /out/maya-nemochonk /opt/maya/build/maya-nemochonk
COPY --from=build /out/lib/ /opt/maya/lib/
RUN chmod 755 /opt/maya/docker/nemochonk/entry.sh
ENV LD_LIBRARY_PATH=/opt/maya/lib PYTHONUNBUFFERED=1 LANG=C.UTF-8 MAYA_UPDATE_CHECK=0 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /opt/maya
ENTRYPOINT ["/opt/maya/docker/nemochonk/entry.sh"]
