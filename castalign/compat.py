import re

import numpy as np

CURRENT_FILE_FORMAT_VERSION = 2

LEGACY_CLASS_NAME_REMAPPINGS = {
    "PointTransformNoInverse": "PointTransformNoAnalyticInverse",
    "TranslateRotate": "Rigid",
    "TranslateRotate2D": "Rigid",
    "TranslateRotateRescaleByPlane": "LaminarAffine",
    "TranslateRotateRescale": "Affine",
    "FlipFixed": "FlipParametric",
    "TranslateFixed": "TranslateParametric",
    "TranslateRotateFixed": "RigidParametric",
    "TranslateRotateRescaleFixed": "AffineParametric",
    "TranslateRotateRescale2DFixed": "_legacy_trr2d_parametric",
    "ShearFixed": "_legacy_shear_parametric",
    "MatrixFixed": "MatrixParametric",
    "Rescale": "RescaleParametric",
    "Triangulation2D": "LaminarTriangulation",
    "AffineFixed": "AffineParametric",
    "TranslateRotateRescaleParametric": "AffineParametric",
    "TranslateRotateRescale2DParametric": "_legacy_trr2d_parametric",
    "ShearParametric": "_legacy_shear_parametric",
    "Shear": "_legacy_shear_parametric",
}


def _legacy_trr2d_parametric_factory(base_globals):
    affine_parametric = base_globals["AffineParametric"]

    def _legacy_trr2d_parametric(**kwargs):
        y = kwargs.pop("y", 0.0)
        x = kwargs.pop("x", 0.0)
        rotate = kwargs.pop("rotate", 0.0)
        scale = kwargs.pop("scale", 1.0)
        invert = kwargs.pop("invert", False)
        z = kwargs.pop("z", 0.0)
        return affine_parametric(
            z=z,
            y=y,
            x=x,
            zrotate=rotate,
            yrotate=0.0,
            xrotate=0.0,
            zscale=1.0,
            yscale=scale,
            xscale=scale,
            yzshear=0.0,
            xzshear=0.0,
            xyshear=0.0,
            invert=invert,
        )

    return _legacy_trr2d_parametric


def _legacy_shear_parametric_factory(base_globals):
    affine_parametric = base_globals["AffineParametric"]

    def _legacy_shear_parametric(**kwargs):
        z = kwargs.pop("zshift", kwargs.pop("z", 0.0))
        y = kwargs.pop("yshift", kwargs.pop("y", 0.0))
        x = kwargs.pop("xshift", kwargs.pop("x", 0.0))
        yzshear = kwargs.pop("yzshear", 0.0)
        xzshear = kwargs.pop("xzshear", 0.0)
        xyshear = kwargs.pop("xyshear", 0.0)
        invert = kwargs.pop("invert", False)
        return affine_parametric(
            z=z,
            y=y,
            x=x,
            zrotate=0.0,
            yrotate=0.0,
            xrotate=0.0,
            zscale=1.0,
            yscale=1.0,
            xscale=1.0,
            yzshear=yzshear,
            xzshear=xzshear,
            xyshear=xyshear,
            invert=invert,
        )

    return _legacy_shear_parametric


def get_legacy_eval_namespace(base_globals):
    return {
        "_legacy_trr2d_parametric": _legacy_trr2d_parametric_factory(base_globals),
        "_legacy_shear_parametric": _legacy_shear_parametric_factory(base_globals),
    }


def apply_legacy_class_remappings(text):
    remapped = text
    for old, new in sorted(LEGACY_CLASS_NAME_REMAPPINGS.items(), key=lambda kv: -len(kv[0])):
        remapped = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", new, remapped)
    return remapped


def convert_reference_nodes(graph, references):
    """Replace "reference" nodes from an older file with regular nodes.

    Older versions of castalign let a node be defined as a "reference" node, i.e.,
    one whose image wasn't stored permanently but was computed from a combination of
    a *referenced* node's image and a transform path between the two. This feature
    has been dropped; this function computes a reference node's image once (when the
    file is loaded) and stores it on the node as a regular image, saved to the .db
    when the Graph is next saved. A node whose image can't be computed is left without
    an image.

    Parameters
    ----------
    graph : castalign.graph.Graph
        A Graph just loaded from the file.
    references : dict
        ``{node: referenced_node}`` for each reference node.  Nothing is done if
        it's empty.
    """
    if len(references) == 0:
        return

    pending = dict(references)
    failed = {}

    def convert(node):
        source = pending.pop(node)
        graph.node_images.pop(node, None)  # Drop the image placeholder until we compute it below (if we can)
        if source in pending:  # The source is a reference node too and needs converting first
            convert(source)
        try:
            tform = graph.get_transform(source, node)
            source_image = graph.get_image(source)
            image = tform.transform_image(source_image)
            # Stored images have no origin (they start at 0), so an image moved elsewhere (an
            # ndarray_shifted with an origin) would be misplaced if stored as it is.
            # I don't think this is a common or meaningful case so dropping the image is simplest.
            # Reference nodes for rescaling, Identity or flips with their thickness set,
            # which don't move images, should be computed cleanly.
            if np.any(getattr(image, "origin", 0) != 0):
                raise RuntimeError("the image doesn't start at 0 in this node's space")
            graph.replace_node_image(node, np.asarray(image))  # Add the computed image to the node
        except Exception as e:
            failed[node] = str(e)

    for node in references:
        if node in pending:
            convert(node)
    message = (
        f"This file has {len(references)} reference node(s), whose image was computed from "
        "another node's image. Reference nodes are no longer supported."
    )
    done = [n for n in references if n not in failed]
    if len(done) > 0:
        message += f" Their images were computed now and will be saved as ordinary images: {', '.join(done)}."
    if len(failed) > 0:
        message += " Could not compute (left without an image): "
        message += "; ".join(f"{n} ({reason})" for n, reason in failed.items()) + "."
    print(message)


def warn_about_cycles(graph):
    """Warn if a graph loaded from an older file has cycles.

    Older versions of castalign allowed more than one route between two nodes
    (a cycle).  Such a graph still loads and saves, but edges can't be added
    between nodes that are already connected.

    Parameters
    ----------
    graph : castalign.graph.Graph
        A Graph just loaded from the file.
    """
    cycle = graph._is_acyclic()
    if cycle is True:
        return
    n_edges = sum(len(neighbours) for neighbours in graph.edges.values()) // 2
    n_to_remove = n_edges - len(graph.nodes) + len(graph.connected_components())
    print(
        "This graph has cycles (more than one route between some nodes), which are no longer "
        f"supported. For example: {' -> '.join(cycle)}. Removing {n_to_remove} edge(s) would "
        "leave none."
    )
