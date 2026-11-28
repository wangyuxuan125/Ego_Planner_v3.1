#pragma once

#include <Eigen/Eigen>
#include <vector>
#include <string>

// Use YOUR decomp_util headers (many versions put classes in global namespace)
#include "decomp_util/ellipsoid_decomp.h"
#include "decomp_geometry/polyhedron.h"

// forward declarations
class GridMap;
namespace poly_traj { class Trajectory; }

namespace ego_planner {

class CorridorGenerator
{
public:
  struct Options
  {
    double obstacle_sample_res = 0.20;
    double local_box_margin    = 2.0;
    bool   use_endpoints_only  = true;
    double seed_shrink         = 0.0;

    // MINVO-aware adaptive bbox
    bool enable_minvo_adaptive_bbox = true;
    double minvo_bbox_gain_x = 0.35;
    double minvo_bbox_gain_y = 0.35;
    double minvo_bbox_gain_z = 0.35;

    // New corridor shaping switch:
    //   0 fixed local normal extent
    //   1 weighted-and-clipped model: d_bar = clip(w_s*d_s + w_m*d_m, d_min, d_max)
    //   2 legacy heuristic, for reproducing current version
    int corridor_shape_mode = 2;
      
    double shape_w_sample = 0.5;
    double shape_w_minvo  = 0.5;
      
    // These are local full extents, not half widths.
    Eigen::Vector3d shape_d_min   = Eigen::Vector3d(0.30, 0.04, 0.03);
    Eigen::Vector3d shape_d_max   = Eigen::Vector3d(8.00, 1.00, 0.80);
    Eigen::Vector3d shape_d_fixed = Eigen::Vector3d(0.30, 0.12, 0.12);
  };

  struct ShapeLog
  {
    int piece_id = -1;

    Eigen::Vector3d d_sample = Eigen::Vector3d::Zero();
    Eigen::Vector3d d_minvo  = Eigen::Vector3d::Zero();
    Eigen::Vector3d d_raw    = Eigen::Vector3d::Zero();
    Eigen::Vector3d d_bar    = Eigen::Vector3d::Zero();

    int obs_count = 0;
    int has_obs_centroid = 0;

    Eigen::Vector3d obs_centroid_world = Eigen::Vector3d::Zero();
    Eigen::Vector3d safe_dir_world = Eigen::Vector3d::Zero();

    double w_sample = 0.5;
    double w_minvo = 0.5;

    int clip_x = 0;   // 1 表示 x 方向被 clip
    int clip_y = 0;
    int clip_z = 0;
  };

  const std::vector<ShapeLog>& getLastShapeLogs() const
  {
    return last_shape_logs_;
  }

  CorridorGenerator() = default;
  explicit CorridorGenerator(const Options& opt) : opt_(opt) {}

  // IMPORTANT: Polyhedron/EllipsoidDecomp are assumed to be in GLOBAL namespace
  bool buildPerPieceCorridor(
      const poly_traj::Trajectory& traj,
      const std::vector<double>& durs,
      const std::vector<Eigen::Matrix<double,3,6>>& minvo_ctrl_pts,
      std::vector<Polyhedron<3>>& poly_out,
      std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>* bboxes_out,
      std::vector<int>* obs_count_out,
      GridMap* grid_map) const;

private:
  Options opt_;
  mutable std::vector<ShapeLog> last_shape_logs_;   // 存储最后一次调用的 shape logs
  
  bool computeBBox(const std::vector<Eigen::Vector3d>& seeds,
                   Eigen::Vector3d& bmin, Eigen::Vector3d& bmax) const;

  void shrinkSeeds(std::vector<Eigen::Vector3d>& seeds) const;

  void sampleInflatedObstaclesInBox(
    GridMap* grid_map,
    const Eigen::Vector3d& bmin,
    const Eigen::Vector3d& bmax,
    vec_Vecf<3>& obs_pts) const;

};

} // namespace ego_planner
