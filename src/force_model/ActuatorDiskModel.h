
#pragma once

#ifndef TURBINECORE_ACTUATORDISKMODEL_H
#define TURBINECORE_ACTUATORDISKMODEL_H

#include <core/math/Constants.h>
#include <core/math/all.h>

#include "wind_turbine_core/ProjectDefines.h"
#include "data_interpolator/DataInterpolator.h"
#include "conversion/Conversion.h"

#include "force_model/ForceModel.h"

namespace turbine_core {

    namespace force_model {

        template< typename Interpolator_T, typename ForceDistributor_T >
        class ActuatorDiskModelBase : public ForceModel {

        public:

            HOST_DEVICE_PREFIX ActuatorDiskModelBase() = default;

            HOST_DEVICE_PREFIX ActuatorDiskModelBase( ActuatorDiskModelBase && model ) = delete;

            HOST_DEVICE_PREFIX ActuatorDiskModelBase & operator=( ActuatorDiskModelBase && model ) = delete;

            HOST_DEVICE_PREFIX ~ActuatorDiskModelBase() override {
                delete point_;
            }

            HOST_DEVICE_PREFIX ActuatorData * points() override {
                return point_;
            }

            HOST_DEVICE_PREFIX bool * remotePoint() override {
                return nullptr;
            }

        private:

            HOST_DEVICE_PREFIX ActuatorDiskModelBase * do_clone() const = 0;

            HOST_DEVICE_PREFIX void do_evaluateDensityAndVelocity( const blockforest::BlockInfo & blockInfo,
                                                                   const projectors::Projectors & projectors,
                                                                   const Point3 <real_t> *physicalPoints,
                                                                   uint_t pointIdy) override {

                if (pointIdy > 0) return;
                const auto & domainBB = blockInfo.getAABB();

                [[maybe_unused]] const auto & domainBBMin = domainBB.min();
                assert( domainBBMin[0] >= 0 && domainBBMin[1] >= 0 && domainBBMin[2] >= 0 && "Min corner of domain must not have negative coordinates." );

                auto & point = physicalPoints[0];

                auto currentPosition = point.position;
                if( domainBB.contains(currentPosition) ) {

                    auto densityInterpolator  = projectors.getDensityInterpolator<Interpolator_T>();
                    auto velocityInterpolator  = projectors.getVelocityInterpolator<Interpolator_T>();

                    real_t localDensity{};
                    real_t velocity[3]{};
                    densityInterpolator->get(currentPosition[0], currentPosition[1], currentPosition[2], &localDensity);
                    velocityInterpolator->get(currentPosition[0], currentPosition[1], currentPosition[2], velocity);
                    Vector3<real_t> windVelocityGlobal{velocity[0], velocity[1], velocity[2]};

                    point_->density = localDensity;

                    const auto refLength = ceil(radius_);

                    Vector3<real_t> prevWindVelocityGlobal = point_->windVelocityGlobal;
                    const auto particleVel = prevWindVelocityGlobal.length();

                    const auto smoothing = math::min(real_t(exp( - real_t(2.0) * math::pi * particleVel / refLength * real_t(1.0) )), real_t(0.98));
                    point_->windVelocityGlobal = smoothing * prevWindVelocityGlobal + (real_t(1.0) - smoothing) * windVelocityGlobal;
                }
            }

            HOST_DEVICE_PREFIX void do_calculateForces( const Point3<real_t> * physicalPoints,
                                                        const Point3<real_t> * ) = 0;

            HOST_DEVICE_PREFIX void do_spreadForces( const blockforest::BlockInfo & blockInfo,
                                                     const projectors::Projectors & projectors,
                                                     const Point3 <real_t> *physicalPoints,
                                                     uint_t pointIdy) override {

                auto forceDistributor = projectors.getForceDistributor<ForceDistributor_T>();

                using K_T = typename ForceDistributor_T::Kernel;
                const Vector3<real_t> kernelWidth (K_T::xWidth, K_T::yWidth, K_T::zWidth);

                const auto & extendedBlockBB = blockInfo.getAABB().getExtended(kernelWidth);

                const auto & diskCenter = physicalPoints[0].position;
                const auto & orientation = physicalPoints[0].orientation;

                auto min = Vector3<real_t>(1, 1, 1) * INFINITY;
                auto max = Vector3<real_t>(-1, -1, -1) * INFINITY;

                // Corners of aligned disk bounding box
                Vector3<real_t> corners[8];
                corners[0] = Vector3<real_t>{real_t(-0.5), -radius_, -radius_};
                corners[1] = Vector3<real_t>{real_t(-0.5), -radius_, +radius_};
                corners[2] = Vector3<real_t>{real_t(-0.5), +radius_, -radius_};
                corners[3] = Vector3<real_t>{real_t(-0.5), +radius_, +radius_};
                corners[4] = Vector3<real_t>{real_t(+0.5), -radius_, -radius_};
                corners[5] = Vector3<real_t>{real_t(+0.5), -radius_, +radius_};
                corners[6] = Vector3<real_t>{real_t(+0.5), +radius_, -radius_};
                corners[7] = Vector3<real_t>{real_t(+0.5), +radius_, +radius_};

                for (uint_t i = 0; i < 8; ++i) {
                    auto transformed = orientation.getInverse().rotate(corners[i]);
                    for (uint_t d = 0; d < 3; ++d) {
                        min[d] = ::fmin(min[d], transformed[d]);
                        max[d] = ::fmax(max[d], transformed[d]);
                    }
                }

                //FIXME the explicit coordinate exchange (x-z) accounts for the difference in local coordinate system, i.e.,
                // the global x-axis is the disk-local z-axis; can this be automised so that it works for any disks ?
                const int xMin{int(floor(min[2]))}, xMax{int(ceil(max[2]))};
                const int yMin{int(floor(min[1]))}, yMax{int(ceil(max[1]))};
                const int zMin{int(floor(min[0]))}, zMax{int(ceil(max[0]))};

                int dimX = xMax - xMin;
                int dimY = yMax - yMin;
                int dimZ = zMax - zMin;

                if (int(pointIdy) >= dimX * dimY * dimZ)
                    return;

                int k = int(pointIdy) / (dimX * dimY) + zMin;
                int j = (int(pointIdy) % (dimX * dimY)) / dimX + yMin;
                int i = (int(pointIdy) % dimX) + xMin;

                if (i < xMax && j < yMax && k < zMax) {
                    // TODO: improve this temporary fix: an epsilon is introduced to avoid a
                    // "-0" distance after projection into the disk point reference frame, which
                    // excludes this valid point from the if-condition.
                    Vector3 <real_t> currentPosition{
                            diskCenter[0] + real_t(i) + real_t(1e-5),
                            diskCenter[1] + real_t(j),
                            diskCenter[2] + real_t(k)
                    };

                    if (!extendedBlockBB.contains(currentPosition)) {
                        return;
                    }

                    auto &point = physicalPoints[0];
                    Vector3 <real_t> distance = currentPosition - point.position;
                    auto distanceLocal = point.orientation.getInverse().rotate(distance);

                    if (distanceLocal[0] * distanceLocal[0] + distanceLocal[1] * distanceLocal[1] <= radius_ * radius_
                        && distanceLocal[2] < 1. && distanceLocal[2] >= 0.) {
                        forceDistributor->distribute(currentPosition[0], currentPosition[1], currentPosition[2],
                                                     point_->forcesGlobal.data());
                    }
                }
            }

        public:

            real_t radius_{};
            ActuatorData * point_{nullptr};
        };

        template< typename Interpolator_T, typename ForceDistributor_T >
        class ActuatorDiskModelConst final: public ActuatorDiskModelBase<Interpolator_T, ForceDistributor_T> {

        public:

            using Base = ActuatorDiskModelBase<Interpolator_T, ForceDistributor_T>;

            HOST_DEVICE_PREFIX explicit ActuatorDiskModelConst(const real_t radius, const real_t drag)
                : Base(), drag_{drag}
            {
                this->radius_ = fmax(radius, real_t(1));
                this->point_ = new ActuatorData;
            }

            HOST_DEVICE_PREFIX ActuatorDiskModelConst(const ActuatorDiskModelConst & model)
                : Base(), drag_(model.drag_)
            {
                this->radius_ = model.radius_;
                if(model.point_)
                    this->point_ = new ActuatorData(*model.point_);
            }

            HOST_DEVICE_PREFIX ActuatorDiskModelConst & operator=(const ActuatorDiskModelConst & model) {
                if(this != &model) {
                    this->radius_ = model.radius_;
                    this->drag_ = model.drag_;
                    this->point_ = new ActuatorData(*model.point_);
                }
                return *this;
            }

        private:

            HOST_DEVICE_PREFIX Base* do_clone() const override  {
                return new ActuatorDiskModelConst(*this);
            }

            HOST_DEVICE_PREFIX void do_print() const override {
                printf("ActuatorDiskModel radius and drag = %f %f\n", this->radius_, this->drag_);
            }

            HOST_DEVICE_PREFIX void do_calculateForces( const Point3<real_t> * physicalPoints,
                                                        const Point3<real_t> * ) override {

                Vector3<real_t> windVelocityLocal = physicalPoints[0].orientation.getInverse().rotate(
                    this->point_->windVelocityGlobal
                );
                real_t velocityMagnitude = fabs(windVelocityLocal[2]);

                auto fz = real_t(this->drag_ * real_t(0.5) * this->point_->density * pow(velocityMagnitude, 2.0));

                Vector3<real_t> forcesLocal{0, 0, fz};
                this->point_->forcesGlobal = physicalPoints[0].orientation.rotate(forcesLocal);
            }

            HOST_DEVICE_PREFIX bool getDiskCoefficients(
                    const real_t rotorVelocity, real_t & cp, real_t & ct) const override {
                cp = real_t(0.0);
                ct = drag_;
                return true;
            }

        public:

            real_t drag_{0};

        };

        template< typename Interpolator_T, typename ForceDistributor_T >
        class ActuatorDiskModelInterp final: public ActuatorDiskModelBase<Interpolator_T, ForceDistributor_T>  {

        public:

            using Base = ActuatorDiskModelBase<Interpolator_T, ForceDistributor_T>;

            HOST_PREFIX explicit ActuatorDiskModelInterp(
                const real_t radius, const std::string &filename)
                : Base()
            {
                this->radius_ = fmax(radius, real_t(1));
                this->point_ = new ActuatorData;

                std::ifstream file(filename);
                std::string line;

                std::vector<real_t> velocities;
                std::vector<Vector2<real_t>> coeffs_rotor;

                if (!file.is_open())
                {
                    WALBERLA_ABORT("Error opening file " << filename << ", please check file existence.");
                }
                else
                {
                    std::getline(file, line); // skip header
                    std::getline(file, line); // skip separation line

                    std::getline(file, line); // Read nPoints_
                    std::stringstream inHeader(line);
                    inHeader >> nPoints_;

                    std::getline(file, line); // skip separation line

                    while (std::getline(file, line))
                    {

                        bool is_empty = true;
                        for (char ch : line)
                        {
                            is_empty = is_empty && isspace(ch);
                        }
                        if (is_empty)
                            continue;

                        std::stringstream in(line);
                        real_t Uwind, cp, ct;
                        in >> Uwind >> cp >> ct;

                        // calculate corresponding induction factor (from Madsen et al. 2020)
                        // can account for high induction (turbulent wake state) and is
                        // almost identical to classical formulation from momentum
                        // equilibrium: 0.5*(1 - sqrt(1 - ct))
                        const real_t induction = \
                            static_cast<real_t>(0.2460)*ct \
                            + static_cast<real_t>(0.0586)*pow(ct,2) \
                            + static_cast<real_t>(0.0883)*pow(ct,3);

                        const real_t U_rotor_SI = Uwind*(static_cast<real_t>(1.0) - induction);
                        // convert to lattice velocity to avoid need to convert at
                        // do_calculateForces
                        const real_t U_rotor_LU = U_rotor_SI*Conversion::C_t()/Conversion::C_l();
                        velocities.push_back(U_rotor_LU);

                        // coeffs based on the rotor velocity and not the inflow velocity
                        const real_t over_ind = static_cast<real_t>(1.0) / (static_cast<real_t>(1.0) - induction);
                        
                        const real_t cp_rotor = cp * pow(over_ind, 3);
                        const real_t ct_rotor = ct * pow(over_ind, 2);
                        
                        coeffs_rotor.emplace_back(cp_rotor, ct_rotor);
                    }

                    file.close();
                }

                this->cpct_interpolator_.setPoints(velocities.size(), velocities.data(), coeffs_rotor.data());
            }

            HOST_DEVICE_PREFIX explicit ActuatorDiskModelInterp(const ActuatorDiskModelInterp & model)
                : Base(), nPoints_(model.nPoints_), cpct_interpolator_(model.cpct_interpolator_)
            {
                this->radius_ = model.radius_;
                if(model.point_)
                    this->point_ = new ActuatorData(*model.point_);
            }

            // constructor for GPU
            HOST_DEVICE_PREFIX ActuatorDiskModelInterp(
                const real_t radius,
                const uint_t nPoints,
                real_t * velocities,
                Vector2<real_t> * cpcts
            )
                : Base(), nPoints_(nPoints)
            {
                this->radius_ = fmax(radius, real_t(1));
                this->point_ = new ActuatorData;
                cpct_interpolator_.setPoints(nPoints, velocities, cpcts);
            }

            HOST_DEVICE_PREFIX ActuatorDiskModelInterp & operator=(const ActuatorDiskModelInterp & model) {
                if(this != &model) {
                    this->radius_ = model.radius_;
                    this->cpct_interpolator_ = model.cpct_interpolator_;
                    this->point_ = new ActuatorData(*model.point_);
                }
                return *this;
            }

            HOST_DEVICE_PREFIX data_interpolation::DataInterpolator<real_t, Vector2<real_t>, false> * cpct_interpolator() {
                return &cpct_interpolator_;
            }

            HOST_DEVICE_PREFIX bool getDiskCoefficients(
                    const real_t rotorVelocity, real_t & cp, real_t & ct) const override {
                const Vector2<real_t> cpct = cpct_interpolator_(rotorVelocity);
                cp = cpct[0];
                ct = cpct[1];
                return true;
            }

        private:

            HOST_DEVICE_PREFIX Base* do_clone() const override  {
                return new ActuatorDiskModelInterp(*this);
            }

            HOST_DEVICE_PREFIX void do_print() const override {
                printf("ActuatorDiskModelInterp radius and n = %f %d\n",
                    this->radius_, static_cast<int>(this->nPoints_)
                );
            }

            HOST_DEVICE_PREFIX void do_calculateForces( const Point3<real_t> * physicalPoints,
                                                        const Point3<real_t> * ) override {

                Vector3<real_t> windVelocityLocal = physicalPoints[0].orientation.getInverse().rotate(
                    this->point_->windVelocityGlobal
                );
                const real_t velocityMagnitude = fabs(windVelocityLocal[2]);

                // cp is not used!
                const Vector2<real_t> cpct = this->cpct_interpolator_(velocityMagnitude);
                auto fz = real_t(cpct[1] * real_t(0.5) * this->point_->density * pow(velocityMagnitude, 2.0));

                Vector3<real_t> forcesLocal{0, 0, fz};
                this->point_->forcesGlobal = physicalPoints[0].orientation.rotate(forcesLocal);
            }

        public:

            uint_t nPoints_{0};
            data_interpolation::DataInterpolator<real_t, Vector2<real_t>, false> cpct_interpolator_{};

        };

    }

}

#endif //TURBINECORE_ACTUATORDISKMODEL_H
