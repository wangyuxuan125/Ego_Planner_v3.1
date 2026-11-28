#include "optimizer/corridor_generator.h"
#include "optimizer/poly_traj_utils.hpp"

#include <ros/ros.h>
#include <algorithm>
#include <cmath>

#include "plan_env/grid_map.h"

// static constexpr bool kDebugAdaptiveCorridor = false;
static constexpr bool kDebugAdaptiveCorridor = true;

namespace ego_planner
{

static inline double clamp01(double v, double lo, double hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}

bool CorridorGenerator::computeBBox(const std::vector<Eigen::Vector3d>& seeds,
                                    Eigen::Vector3d& bmin,
                                    Eigen::Vector3d& bmax) const
{
  if (seeds.empty())
  {
    ROS_ERROR("[CorridorGenerator] computeBBox got empty seeds");
    return false;
  }

  for (size_t i = 0; i < seeds.size(); ++i)
  {
    const auto& p = seeds[i];
    if (!p.allFinite())
    {
      ROS_ERROR("[CorridorGenerator] seed[%zu] invalid: [%f, %f, %f]",
                i, p.x(), p.y(), p.z());
      return false;
    }
  }

  bmin = seeds.front();
  bmax = seeds.front();

  for (const auto& p : seeds)
  {
    bmin = bmin.cwiseMin(p);
    bmax = bmax.cwiseMax(p);
  }

  if (!bmin.allFinite() || !bmax.allFinite())
  {
    ROS_ERROR("[CorridorGenerator] bbox before margin invalid: "
              "bmin=[%f, %f, %f], bmax=[%f, %f, %f]",
              bmin.x(), bmin.y(), bmin.z(),
              bmax.x(), bmax.y(), bmax.z());
    return false;
  }

  if (!std::isfinite(opt_.local_box_margin))
  {
    ROS_ERROR("[CorridorGenerator] local_box_margin invalid: %f",
              opt_.local_box_margin);
    return false;
  }

  bmin.array() -= opt_.local_box_margin;
  bmax.array() += opt_.local_box_margin;

  if (!bmin.allFinite() || !bmax.allFinite())
  {
    ROS_ERROR("[CorridorGenerator] bbox after margin invalid: "
              "bmin=[%f, %f, %f], bmax=[%f, %f, %f], margin=%f",
              bmin.x(), bmin.y(), bmin.z(),
              bmax.x(), bmax.y(), bmax.z(),
              opt_.local_box_margin);
    return false;
  }

  return true;
}

void CorridorGenerator::shrinkSeeds(std::vector<Eigen::Vector3d>& seeds) const
{
  if (opt_.seed_shrink <= 0.0 || seeds.empty())
    return;

  Eigen::Vector3d c = Eigen::Vector3d::Zero();
  for (const auto& p : seeds)
    c += p;
  c /= static_cast<double>(seeds.size());

  const double a = clamp01(opt_.seed_shrink, 0.0, 0.49);
  for (auto& p : seeds)
    p = (1.0 - a) * p + a * c;
}

void CorridorGenerator::sampleInflatedObstaclesInBox(
    GridMap* grid_map,
    const Eigen::Vector3d& bmin,
    const Eigen::Vector3d& bmax,
    vec_Vecf<3>& obs_pts) const
{
  obs_pts.clear();
  if (!grid_map)
    return;

  pcl::PointCloud<pcl::PointXYZ> cloud;
  grid_map->getInflatedCloudCopy(cloud);

  obs_pts.reserve(cloud.size());
  for (const auto& pt : cloud.points)
  {
    if (pt.x < bmin.x() || pt.x > bmax.x())
      continue;
    if (pt.y < bmin.y() || pt.y > bmax.y())
      continue;
    if (pt.z < bmin.z() || pt.z > bmax.z())
      continue;

    obs_pts.emplace_back(pt.x, pt.y, pt.z);
  }

  ROS_WARN("[Corridor] bbox filtered obs = %zu", obs_pts.size());
}

bool CorridorGenerator::buildPerPieceCorridor(
    const poly_traj::Trajectory& traj,
    const std::vector<double>& durs,
    const std::vector<Eigen::Matrix<double, 3, 6>>& minvo_ctrl_pts,
    std::vector<Polyhedron<3>>& poly_out,
    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>* bboxes_out,
    std::vector<int>* obs_count_out,
    GridMap* grid_map) const
{
  const int N = static_cast<int>(durs.size());
  if (N <= 0)
  {
    ROS_WARN("[CorridorGenerator] empty durations");
    return false;
  }

  if (static_cast<int>(minvo_ctrl_pts.size()) != N)
  {
    ROS_ERROR("[CorridorGenerator] minvo_ctrl_pts size mismatch: %zu vs %d",
              minvo_ctrl_pts.size(), N);
    return false;
  }

  if (!grid_map)
  {
    ROS_ERROR("[CorridorGenerator] grid_map is null");
    return false;
  }

  last_shape_logs_.clear();
  poly_out.clear();
  poly_out.resize(N);

  if (bboxes_out)
  {
    bboxes_out->clear();
    bboxes_out->reserve(N);
  }

  for (int i = 0; i < N; ++i)
  {
    const ros::Time t_piece0 = ros::Time::now();
    const double Ti = durs[i];

    if (!std::isfinite(Ti) || Ti <= 1e-6)
    {
      ROS_WARN("[CorridorGenerator] bad duration T=%.6f at piece %d", Ti, i);
      return false;
    }

    // 1) MINVO control points as raw seeds (for reference / optional use)
    std::vector<Eigen::Vector3d> minvo_seeds;
    minvo_seeds.reserve(6);
    for (int k = 0; k < 6; ++k)
    {
      minvo_seeds.push_back(minvo_ctrl_pts[i].col(k));
    }

    for (int k = 0; k < 6; ++k)
    {
      const auto& s = minvo_seeds[k];
      if (!s.allFinite())
      {
        ROS_ERROR("[Corridor] piece %d minvo seed[%d] not finite", i, k);
        return false;
      }
      if (s.cwiseAbs().maxCoeff() > 1e3)
      {
        ROS_ERROR("[Corridor] piece %d minvo seed[%d] too large: [%f, %f, %f]",
                  i, k, s.x(), s.y(), s.z());
        return false;
      }
    }

    // 2) Use trajectory samples to build obstacle-aware corridor bbox/path
    std::vector<Eigen::Vector3d> traj_samples;
    traj_samples.reserve(11);
    for (int s = 0; s <= 10; ++s)
    {
      double tt = Ti * (static_cast<double>(s) / 10.0);
      Eigen::Vector3d pt = traj.getPiece(i).getPos(tt);

      if (!pt.allFinite())
      {
        ROS_ERROR("[CorridorGenerator] traj sample not finite at piece %d, sample %d", i, s);
        return false;
      }

      traj_samples.push_back(pt);
    }
    // 2.1 build local frame from trajectory direction
    Eigen::Vector3d p0 = traj_samples.front();
    Eigen::Vector3d p1 = traj_samples.back();

    Eigen::Vector3d tangent = p1 - p0;
    double tang_norm = tangent.norm();
    if (tang_norm < 1e-6)
    {
      ROS_ERROR("[CorridorGenerator] piece %d tangent degenerate", i);
      return false;
    }
    tangent /= tang_norm;

    // choose a reference axis not parallel to tangent
    Eigen::Vector3d ref(0.0, 0.0, 1.0);
    if (std::fabs(tangent.dot(ref)) > 0.9)
    {
      ref = Eigen::Vector3d(1.0, 0.0, 0.0);
    }

    Eigen::Vector3d normal1 = tangent.cross(ref).normalized();
    Eigen::Vector3d normal2 = tangent.cross(normal1).normalized();

    auto projectToLocal = [&](const Eigen::Vector3d& p)
    {
      Eigen::Vector3d d = p - p0;
      return Eigen::Vector3d(d.dot(tangent), d.dot(normal1), d.dot(normal2));
    };

    // 2.2 local extent of trajectory samples
    Eigen::Vector3d traj_local_bmin = projectToLocal(traj_samples.front());
    Eigen::Vector3d traj_local_bmax = traj_local_bmin;

    for (const auto& p : traj_samples)
    {
      Eigen::Vector3d q = projectToLocal(p);
      traj_local_bmin = traj_local_bmin.cwiseMin(q);
      traj_local_bmax = traj_local_bmax.cwiseMax(q);
    }

    Eigen::Vector3d traj_local_extent = traj_local_bmax - traj_local_bmin;

    // 2.3 local extent of MINVO control points
    Eigen::Vector3d minvo_local_bmin = projectToLocal(minvo_ctrl_pts[i].col(0));
    Eigen::Vector3d minvo_local_bmax = minvo_local_bmin;

    for (int k = 1; k < 6; ++k)
    {
      Eigen::Vector3d q = projectToLocal(minvo_ctrl_pts[i].col(k));
      minvo_local_bmin = minvo_local_bmin.cwiseMin(q);
      minvo_local_bmax = minvo_local_bmax.cwiseMax(q);
    }

    Eigen::Vector3d minvo_local_extent = minvo_local_bmax - minvo_local_bmin;

    // 2.4 local centroid deviation between trajectory samples and MINVO ctrl points
    Eigen::Vector3d traj_center = Eigen::Vector3d::Zero();
    for (const auto& p : traj_samples)
    {
      traj_center += p;
    }
    traj_center /= static_cast<double>(traj_samples.size());

    Eigen::Vector3d minvo_center = Eigen::Vector3d::Zero();
    for (int k = 0; k < 6; ++k)
    {
      minvo_center += minvo_ctrl_pts[i].col(k);
    }
    minvo_center /= 6.0;

    Eigen::Vector3d traj_center_local  = projectToLocal(traj_center);
    Eigen::Vector3d minvo_center_local = projectToLocal(minvo_center);

    double dev_n1 = std::fabs(minvo_center_local.y() - traj_center_local.y());
    double dev_n2 = std::fabs(minvo_center_local.z() - traj_center_local.z());
    if (kDebugAdaptiveCorridor)
    {
    ROS_WARN("[CENTER-DEV] piece %d traj_center_local=[%f,%f,%f] minvo_center_local=[%f,%f,%f] dev=[%f,%f]",
         i,
         traj_center_local.x(), traj_center_local.y(), traj_center_local.z(),
         minvo_center_local.x(), minvo_center_local.y(), minvo_center_local.z(),
         dev_n1, dev_n2);
    }
    // ROS_WARN("[LOCAL-EXTENT] piece %d traj_local=[%f,%f,%f] minvo_local=[%f,%f,%f]",
    //          i,
    //          traj_local_extent.x(), traj_local_extent.y(), traj_local_extent.z(),
    //          minvo_local_extent.x(), minvo_local_extent.y(), minvo_local_extent.z());

    // 3) world bbox center still from trajectory samples
    std::vector<Eigen::Vector3d> corridor_seeds = traj_samples;
    shrinkSeeds(corridor_seeds);

    // for (const auto& p : corridor_seeds)
    // {
    //   if (!p.allFinite())
    //   {
    //     ROS_ERROR("[CorridorGenerator] Found NaN/Inf in corridor seeds at piece %d", i);
    //     return false;
    //   }
    // }

    // 3.1 trajectory bbox (main corridor center/extent source)
    Eigen::Vector3d traj_bmin = corridor_seeds.front();
    Eigen::Vector3d traj_bmax = corridor_seeds.front();
    for (const auto& p : corridor_seeds)
    {
      traj_bmin = traj_bmin.cwiseMin(p);
      traj_bmax = traj_bmax.cwiseMax(p);
    }

    if (!traj_bmin.allFinite() || !traj_bmax.allFinite())
    {
      ROS_ERROR("[CorridorGenerator] Invalid traj bbox at piece %d", i);
      return false;
    }
    
    // 4) local corridor shaping.
    //    mode 0: fixed normal extent, for fixed-corridor ablation.
    //    mode 1: weighted-and-clipped model:
    //            d_bar = clip(w_s * d_s + w_m * d_m, d_min, d_max), w_s + w_m = 1.
    //    mode 2: legacy ratio/gain heuristic, for reproducing current version.
    const double extent_floor_t  = 0.30;
    const double extent_floor_n1 = 0.10;
    const double extent_floor_n2 = 0.08;

    Eigen::Vector3d traj_local_eff;
    traj_local_eff.x() = std::max(traj_local_extent.x(), extent_floor_t);
    traj_local_eff.y() = std::max(traj_local_extent.y(), extent_floor_n1);
    traj_local_eff.z() = std::max(traj_local_extent.z(), extent_floor_n2);

    const double lambda_dev_n1 = 1.0;
    const double lambda_dev_n2 = 1.0;

    double minvo_shape_n1 = minvo_local_extent.y() + lambda_dev_n1 * dev_n1;
    double minvo_shape_n2 = minvo_local_extent.z() + lambda_dev_n2 * dev_n2;

    Eigen::Vector3d local_ratio;
    local_ratio.x() = minvo_local_extent.x() / std::max(traj_local_eff.x(), 1e-6);
    local_ratio.y() = minvo_local_extent.y() / std::max(traj_local_eff.y(), 1e-6);
    local_ratio.z() = minvo_local_extent.z() / std::max(traj_local_eff.z(), 1e-6);

    auto clipScalar = [](double v, double lo, double hi)
    {
      if (hi < lo) std::swap(hi, lo);
      return std::max(lo, std::min(hi, v));
    };

    auto normalizeTwoWeights = [](double& ws, double& wm)
    {
      ws = std::max(0.0, ws);
      wm = std::max(0.0, wm);

      const double s = ws + wm;
      if (s < 1e-6)
      {
        ws = 0.5;
        wm = 0.5;
      }
      else
      {
        ws /= s;
        wm /= s;
      }
    };

    double local_extent_t  = traj_local_eff.x();
    double local_extent_n1 = traj_local_eff.y();
    double local_extent_n2 = traj_local_eff.z();

    double g_n1 = opt_.minvo_bbox_gain_x;
    double g_n2 = opt_.minvo_bbox_gain_y;

    if (opt_.corridor_shape_mode == 0)
    {
      // Fixed corridor shaping ablation.
      // Tangential direction must still cover the trajectory piece;
      // only normal directions are fixed.
      local_extent_t  = std::max(traj_local_eff.x(), opt_.shape_d_fixed.x());
      local_extent_n1 = std::max(opt_.shape_d_fixed.y(), 1e-3);
      local_extent_n2 = std::max(opt_.shape_d_fixed.z(), 1e-3);

      // 记录 ShapeLog (固定模式)
      ShapeLog slog;
      slog.piece_id = i;
      slog.d_sample = traj_local_eff;
      slog.d_minvo  = minvo_local_extent;   // 仍可记录 minvo 原始范围作为参考
      slog.d_raw    = opt_.shape_d_fixed;   // raw 就是固定的目标
      slog.d_bar    = Eigen::Vector3d(local_extent_t, local_extent_n1, local_extent_n2);
      slog.w_sample = 1.0;
      slog.w_minvo  = 0.0;
      slog.clip_x   = 0;  // 固定模式没有 clip 概念，设为 0
      slog.clip_y   = 0;
      slog.clip_z   = 0;
      last_shape_logs_.push_back(slog);
    }
    else if (opt_.corridor_shape_mode == 1)
    {
      // Proposed weighted-and-clipped corridor shaping.
      double ws = opt_.shape_w_sample;
      double wm = opt_.shape_w_minvo;
      normalizeTwoWeights(ws, wm);

      Eigen::Vector3d d_s;
      d_s.x() = traj_local_eff.x();
      d_s.y() = traj_local_eff.y();
      d_s.z() = traj_local_eff.z();

      Eigen::Vector3d d_m;
      // Keep tangential scale sample-dominated to avoid cutting the path.
      d_m.x() = traj_local_eff.x();
      d_m.y() = std::max(minvo_shape_n1, extent_floor_n1);
      d_m.z() = std::max(minvo_shape_n2, extent_floor_n2);

      Eigen::Vector3d raw = ws * d_s + wm * d_m;
      Eigen::Vector3d clipped;

      for (int a = 0; a < 3; ++a)
      {
        clipped[a] = clipScalar(raw[a], opt_.shape_d_min[a], opt_.shape_d_max[a]);
      }

      // Tangential direction should not be clipped below the sampled trajectory extent.
      local_extent_t  = std::max(clipped.x(), traj_local_eff.x());
      local_extent_n1 = clipped.y();
      local_extent_n2 = clipped.z();

      if (kDebugAdaptiveCorridor)
      {
        ROS_WARN("[SHAPE-WCLIP] piece %d ds=[%f,%f,%f] dm=[%f,%f,%f] raw=[%f,%f,%f] clip=[%f,%f,%f] used=[%f,%f,%f] w=[%f,%f]",
                 i,
                 d_s.x(), d_s.y(), d_s.z(),
                 d_m.x(), d_m.y(), d_m.z(),
                 raw.x(), raw.y(), raw.z(),
                 clipped.x(), clipped.y(), clipped.z(),
                 local_extent_t, local_extent_n1, local_extent_n2,
                 ws, wm);
      }
      // 记录 ShapeLog
      ShapeLog slog;
      slog.piece_id = i;
      slog.d_sample = d_s;                              // d_s 已在前面定义
      slog.d_minvo  = d_m;                              // d_m 已在前面定义
      slog.d_raw    = raw;                              // raw 已在前面定义
      slog.d_bar    = Eigen::Vector3d(local_extent_t, local_extent_n1, local_extent_n2);
      slog.w_sample = ws;                               // ws 已定义
      slog.w_minvo  = wm;                               // wm 已定义
      slog.clip_x   = (std::fabs(clipped.x() - raw.x()) > 1e-6) ? 1 : 0;
      slog.clip_y   = (std::fabs(clipped.y() - raw.y()) > 1e-6) ? 1 : 0;
      slog.clip_z   = (std::fabs(clipped.z() - raw.z()) > 1e-6) ? 1 : 0;

      last_shape_logs_.push_back(slog);
    }
    else
    {
      // Legacy shaping block, kept for reproducing old experiments.
      auto adaptiveGain = [](double ratio, double base_gain)
      {
        double extra = 0.0;
        if (ratio > 1.2)
        {
          extra = 0.08 * std::min(ratio - 1.2, 2.5);
        }

        double g = base_gain + extra;
        if (g > 0.45) g = 0.45;
        if (g < 0.0)  g = 0.0;

        return g;
      };

      if (opt_.enable_minvo_adaptive_bbox)
      {
        g_n1 = adaptiveGain(local_ratio.y(), opt_.minvo_bbox_gain_x);
        g_n2 = adaptiveGain(local_ratio.z(), opt_.minvo_bbox_gain_y);
      }

      local_extent_t  = std::max(traj_local_extent.x(), extent_floor_t);
      local_extent_n1 = std::max(traj_local_extent.y(), g_n1 * minvo_shape_n1);
      local_extent_n2 = std::max(traj_local_extent.z(), g_n2 * minvo_shape_n2);

      // ---------- soft lower bound ----------
      const double pref_cross_n1 = 0.04;
      const double pref_cross_n2 = 0.03;
      const double alpha_n1 = 0.35;
      const double alpha_n2 = 0.35;

      double target_n1 = std::max(local_extent_n1, pref_cross_n1);
      double target_n2 = std::max(local_extent_n2, pref_cross_n2);

      local_extent_n1 = (1.0 - alpha_n1) * local_extent_n1 + alpha_n1 * target_n1;
      local_extent_n2 = (1.0 - alpha_n2) * local_extent_n2 + alpha_n2 * target_n2;

      // ---------- hard upper cap ----------
      const double max_cross_ratio_n1 = 0.25;
      const double max_cross_ratio_n2 = 0.25;

      const double max_cross_n1 =
          std::max(0.12, max_cross_ratio_n1 * std::max(local_extent_t, extent_floor_t));
      const double max_cross_n2 =
          std::max(0.12, max_cross_ratio_n2 * std::max(local_extent_t, extent_floor_t));

      local_extent_n1 = std::min(local_extent_n1, max_cross_n1);
      local_extent_n2 = std::min(local_extent_n2, max_cross_n2);

      // 记录 ShapeLog (legacy 模式)
      ShapeLog slog;
      slog.piece_id = i;
      slog.d_sample = traj_local_eff;
      slog.d_minvo  = Eigen::Vector3d(minvo_local_extent.x(), minvo_shape_n1, minvo_shape_n2);
      slog.d_raw    = Eigen::Vector3d(local_extent_t, local_extent_n1, local_extent_n2); 
      slog.d_bar    = Eigen::Vector3d(local_extent_t, local_extent_n1, local_extent_n2);
      slog.w_sample = 1.0;
      slog.w_minvo  = 0.0;
      slog.clip_x   = 0;  
      slog.clip_y   = 0;
      slog.clip_z   = 0;
      last_shape_logs_.push_back(slog);
    }

    local_extent_t  = std::max(local_extent_t,  1e-3);
    local_extent_n1 = std::max(local_extent_n1, 1e-3);
    local_extent_n2 = std::max(local_extent_n2, 1e-3);

    if (kDebugAdaptiveCorridor)
    {
      ROS_WARN("[ADAPT-LOCAL] piece %d mode=%d traj_local=[%f,%f,%f] minvo_local=[%f,%f,%f] dev=[%f,%f] shape=[%f,%f] ratio=[%f,%f,%f] gain_n=[%f,%f] local_used=[%f,%f,%f]",
               i,
               opt_.corridor_shape_mode,
               traj_local_extent.x(), traj_local_extent.y(), traj_local_extent.z(),
               minvo_local_extent.x(), minvo_local_extent.y(), minvo_local_extent.z(),
               dev_n1, dev_n2,
               minvo_shape_n1, minvo_shape_n2,
               local_ratio.x(), local_ratio.y(), local_ratio.z(),
               g_n1, g_n2,
               local_extent_t, local_extent_n1, local_extent_n2);
    }

    // 5) reconstruct conservative world bbox
    Eigen::Vector3d center = 0.5 * (traj_bmin + traj_bmax);
    
    Eigen::Vector3d half_world =
        0.5 * std::abs(local_extent_t)  * tangent.cwiseAbs() +
        0.5 * std::abs(local_extent_n1) * normal1.cwiseAbs() +
        0.5 * std::abs(local_extent_n2) * normal2.cwiseAbs();
    
    Eigen::Vector3d bmin = center - half_world;
    Eigen::Vector3d bmax = center + half_world;

    // add fixed margin
    bmin.array() -= opt_.local_box_margin;
    bmax.array() += opt_.local_box_margin;

    if (!bmin.allFinite() || !bmax.allFinite())
    {
      ROS_ERROR("[CorridorGenerator] Invalid adaptive bbox at piece %d: "
                "[%f, %f, %f] -> [%f, %f, %f]",
                i, bmin.x(), bmin.y(), bmin.z(),
                bmax.x(), bmax.y(), bmax.z());
      return false;
    }

    // optional debug
    // ROS_WARN("[ADAPT-BBOX] piece %d traj_extent=[%f, %f, %f] minvo_extent=[%f, %f, %f] adaptive_extent=[%f, %f, %f]",
    //          i,
    //          traj_extent.x(), traj_extent.y(), traj_extent.z(),
    //          minvo_extent.x(), minvo_extent.y(), minvo_extent.z(),
    //          adaptive_extent.x(), adaptive_extent.y(), adaptive_extent.z());
    
    if (!bmin.allFinite() || !bmax.allFinite())
    {
      ROS_ERROR("[CorridorGenerator] Invalid bounding box at piece %d: "
                "[%f, %f, %f] -> [%f, %f, %f]",
                i, bmin.x(), bmin.y(), bmin.z(),
                bmax.x(), bmax.y(), bmax.z());
      return false;
    }

    if (bboxes_out)
    {
      bboxes_out->push_back({bmin, bmax});
    }

    // 4) obstacles from inflated occupancy
    const ros::Time t_samp0 = ros::Time::now();
    vec_Vecf<3> obs;
    sampleInflatedObstaclesInBox(grid_map, bmin, bmax, obs);
    if (obs_count_out)
    {
      obs_count_out->push_back(static_cast<int>(obs.size()));
    }
      // 4.1) obstacle-distribution information for safe-center guidance.
      //      Use the final corridor bbox and the already-sampled inflated obstacles.
      Eigen::Vector3d obs_centroid_world = Eigen::Vector3d::Zero();
      int has_obs_centroid = 0;

      if (!obs.empty())
      {
        for (size_t oi = 0; oi < obs.size(); ++oi)
        {
          obs_centroid_world += Eigen::Vector3d(
              obs[oi](0),
              obs[oi](1),
              obs[oi](2));
        }

        obs_centroid_world /= static_cast<double>(obs.size());
        has_obs_centroid = 1;
      }

      Eigen::Vector3d safe_dir_world = Eigen::Vector3d::Zero();

      if (has_obs_centroid)
      {
        // Direction from obstacle centroid to corridor center.
        // This points toward the side farther away from local obstacles.
        safe_dir_world = center - obs_centroid_world;

        // Keep only normal-plane component. Tangential shift is not desired here.
        safe_dir_world -= safe_dir_world.dot(tangent) * tangent;

        if (safe_dir_world.norm() > 1e-6)
        {
          safe_dir_world.normalize();
        }
        else
        {
          safe_dir_world.setZero();
          has_obs_centroid = 0;
        }
      }

      // Fill the corresponding ShapeLog entry.
      // ShapeLog was pushed earlier inside the corridor shaping branch.
      if (static_cast<int>(last_shape_logs_.size()) > i)
      {
        last_shape_logs_[i].obs_count = static_cast<int>(obs.size());
        last_shape_logs_[i].has_obs_centroid = has_obs_centroid;
        last_shape_logs_[i].obs_centroid_world = obs_centroid_world;
        last_shape_logs_[i].safe_dir_world = safe_dir_world;
      }
      else
      {
        ROS_WARN("[SAFE-DIR] piece %d shape log missing: shape_size=%zu",
                 i, last_shape_logs_.size());
      }

      if (kDebugAdaptiveCorridor)
      {
        ROS_WARN("[SAFE-DIR] piece %d obs=%zu has=%d center=[%f,%f,%f] obs_centroid=[%f,%f,%f] safe_dir=[%f,%f,%f]",
                 i,
                 obs.size(),
                 has_obs_centroid,
                 center.x(), center.y(), center.z(),
                 obs_centroid_world.x(), obs_centroid_world.y(), obs_centroid_world.z(),
                 safe_dir_world.x(), safe_dir_world.y(), safe_dir_world.z());
      }

    // 5) decomp path: use trajectory samples
    vec_Vecf<3> path;
    // for (const auto& p : traj_samples)
    for (const auto& p : traj_samples)
      path.push_back(p);

    if ((Eigen::Vector3d(path.back()) - Eigen::Vector3d(path.front())).norm() < 1e-3)
    {
      ROS_WARN("[CorridorGenerator] piece %d path degenerate", i);
      return false;
    }

    // 6) EllipsoidDecomp
    EllipsoidDecomp<3> decomp;
    decomp.set_obs(obs);

    Eigen::Vector3d half_bbox = 0.5 * (bmax - bmin);
    if (!half_bbox.allFinite())
    {
      ROS_ERROR("[CorridorGenerator] half_bbox invalid at piece %d", i);
      return false;
    }

  half_bbox.x() = std::max(half_bbox.x(), 1e-3);
  half_bbox.y() = std::max(half_bbox.y(), 1e-3);
  half_bbox.z() = std::max(half_bbox.z(), 1e-3);

    decomp.set_local_bbox(half_bbox);

    const ros::Time t_dil0 = ros::Time::now();
    decomp.dilate(path);

    const auto polys = decomp.get_polyhedrons();
    if (polys.empty())
    {
      ROS_WARN("[CorridorGenerator] decomp failed at piece %d (no polyhedrons)", i);
      return false;
    }

    poly_out[i] = polys.front();

    ROS_WARN("[Corridor] piece %d sampling_dt=%.3f dilate_dt=%.3f total_dt=%.3f obs=%zu",
             i,
             (ros::Time::now() - t_samp0).toSec(),
             (ros::Time::now() - t_dil0).toSec(),
             (ros::Time::now() - t_piece0).toSec(),
             obs.size());
  }

  return true;
}

}  // namespace ego_planner