#ifndef _HEAT_GEODESIC_H_
#define _HEAT_GEODESIC_H_

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <glm/glm.hpp>
#include <vector>

class Mesh;

class HeatGeodesic
{
public:
	typedef Eigen::SparseMatrix<double> SpMat;

	HeatGeodesic(Mesh *mesh);

	void build_operators();
	void factor_heat(double m);
	void factor_poisson();

	void compute(const std::vector<int> &sources);

	void heat_diffusion(const std::vector<int> &sources);
	void compute_gradient();
	void compute_divergence();
	void solve_poisson();

	inline const SpMat &laplacian() const { return _Lc; }
	inline const Eigen::VectorXd &vertex_areas() const { return _A; }
	inline const std::vector<double> &heat() const { return _u; }
	inline const std::vector<glm::dvec3> &field() const { return _X; }
	inline const std::vector<double> &divergence() const { return _div; }
	inline const std::vector<double> &distance() const { return _phi; }

	inline double mean_edge_length() const { return _h; }
	inline double time_step() const { return _t; }
	inline double time_factor() const { return _m; }
	inline bool ready() const { return _heat_ok && _poisson_ok; }

	double build_seconds, heat_factor_seconds, poisson_factor_seconds;
	double heat_seconds, field_seconds, poisson_seconds;

private:
	Mesh *_mesh;

	SpMat _Lc;
	Eigen::VectorXd _A;
	double _h, _t, _m;

	Eigen::SimplicialLDLT<SpMat> _heat_solver;
	Eigen::SimplicialLDLT<SpMat> _poisson_solver;
	bool _heat_ok, _poisson_ok;

	std::vector<double> _u;
	std::vector<glm::dvec3> _X;
	std::vector<double> _div;
	std::vector<double> _phi;
};

#endif
