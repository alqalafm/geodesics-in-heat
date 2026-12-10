#include "heat_geodesic.h"

#include "mesh.h"
#include "vertex.h"
#include "edge.h"
#include "triangle.h"

#include <chrono>
#include <cstdio>

static double seconds_since(std::chrono::steady_clock::time_point start)
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

static glm::dvec3 pos(const Vertex *v)
{
	return glm::dvec3(v->position);
}

static double cotan(const glm::dvec3 &a, const glm::dvec3 &b)
{
	return glm::dot(a, b) / glm::length(glm::cross(a, b));
}

HeatGeodesic::HeatGeodesic(Mesh *mesh) :
	build_seconds(0.0),
	heat_factor_seconds(0.0),
	poisson_factor_seconds(0.0),
	heat_seconds(0.0),
	field_seconds(0.0),
	poisson_seconds(0.0),
	_mesh(mesh),
	_h(0.0),
	_t(0.0),
	_m(1.0),
	_heat_ok(false),
	_poisson_ok(false)
{
}

void HeatGeodesic::build_operators()
{
	auto start = std::chrono::steady_clock::now();

	const int n = (int)_mesh->vertices.size();

	_A = Eigen::VectorXd::Zero(n);

	std::vector<Eigen::Triplet<double>> entries;
	entries.reserve(_mesh->triangles.size() * 12);

	for (Triangle *tri : _mesh->triangles)
	{
		glm::dvec3 p[3] = { pos(tri->vertices[0]), pos(tri->vertices[1]), pos(tri->vertices[2]) };
		double area = 0.5 * glm::length(glm::cross(p[1] - p[0], p[2] - p[0]));

		for (int k = 0; k < 3; ++k)
		{
			int i = (k + 1) % 3;
			int j = (k + 2) % 3;

			_A[tri->vertices[k]->index] += area / 3.0;

			double w = 0.5 * cotan(p[i] - p[k], p[j] - p[k]);
			int vi = (int)tri->vertices[i]->index;
			int vj = (int)tri->vertices[j]->index;

			entries.emplace_back(vi, vj, w);
			entries.emplace_back(vj, vi, w);
			entries.emplace_back(vi, vi, -w);
			entries.emplace_back(vj, vj, -w);
		}
	}

	_Lc.resize(n, n);
	_Lc.setFromTriplets(entries.begin(), entries.end());

	double sum = 0.0;
	for (Edge *e : _mesh->edges)
		sum += glm::length(pos(e->vertices[0]) - pos(e->vertices[1]));
	_h = sum / _mesh->edges.size();

	_u.assign(n, 0.0);
	_div.assign(n, 0.0);
	_phi.assign(n, 0.0);
	_X.assign(_mesh->triangles.size(), glm::dvec3(0.0));

	build_seconds = seconds_since(start);
}

void HeatGeodesic::factor_heat(double m)
{
	auto start = std::chrono::steady_clock::now();

	_m = m;
	_t = m * _h * _h;

	SpMat M(_Lc.rows(), _Lc.cols());
	std::vector<Eigen::Triplet<double>> diag;
	for (int i = 0; i < _A.size(); ++i)
		diag.emplace_back(i, i, _A[i]);
	M.setFromTriplets(diag.begin(), diag.end());

	SpMat H = M - _t * _Lc;
	_heat_solver.compute(H);
	_heat_ok = _heat_solver.info() == Eigen::Success;
	if (!_heat_ok)
		printf("[heat] factorization of A - tLc failed\n");

	heat_factor_seconds = seconds_since(start);
}

void HeatGeodesic::factor_poisson()
{
	auto start = std::chrono::steady_clock::now();

	SpMat I(_Lc.rows(), _Lc.cols());
	I.setIdentity();

	SpMat P = _Lc - 1e-8 * I;
	_poisson_solver.compute(P);
	_poisson_ok = _poisson_solver.info() == Eigen::Success;
	if (!_poisson_ok)
		printf("[heat] factorization of Lc failed\n");

	poisson_factor_seconds = seconds_since(start);
}

void HeatGeodesic::heat_diffusion(const std::vector<int> &sources)
{
	auto start = std::chrono::steady_clock::now();

	Eigen::VectorXd delta = Eigen::VectorXd::Zero(_A.size());
	for (int s : sources)
		delta[s] = 1.0;

	Eigen::VectorXd u = _heat_solver.solve(delta);
	for (int i = 0; i < u.size(); ++i)
		_u[i] = u[i];

	heat_seconds = seconds_since(start);
}

void HeatGeodesic::compute_gradient()
{
    for (Triangle *tri : _mesh->triangles)
    {
        glm::dvec3 p0 = pos(tri->vertices[0]);
        glm::dvec3 p1 = pos(tri->vertices[1]);
        glm::dvec3 p2 = pos(tri->vertices[2]);

        double u0 = _u[tri->vertices[0]->index];
        double u1 = _u[tri->vertices[1]->index];
        double u2 = _u[tri->vertices[2]->index];

        glm::dvec3 n = glm::cross(p1 - p0, p2 - p0);
        double a = glm::dot(n, n);

        _X[tri->index] = glm::dvec3(0.0);

        if (a <= 0.0)
            continue;

        glm::dvec3 grad =
            (u0 * glm::cross(n, p2 - p1) +
             u1 * glm::cross(n, p0 - p2) +
             u2 * glm::cross(n, p1 - p0)) / a;

        double len = glm::length(grad);

        if (len > 0.0)
            _X[tri->index] = -grad / len;
    }
}

void HeatGeodesic::compute_divergence()
{
    _div.assign(_mesh->vertices.size(), 0.0);

    for (Triangle *tri : _mesh->triangles)
    {
        glm::dvec3 p[3] = {
            pos(tri->vertices[0]),
            pos(tri->vertices[1]),
            pos(tri->vertices[2])
        };

        glm::dvec3 n = glm::cross(p[1] - p[0], p[2] - p[0]);
        double len = glm::length(n);

        if (len <= 0.0)
            continue;

        n /= len;

        for (int k = 0; k < 3; ++k)
        {
            int i = (k + 1) % 3;
            int j = (k + 2) % 3;

            glm::dvec3 g = glm::cross(n, p[j] - p[i]);

            _div[tri->vertices[k]->index] -=
                0.5 * glm::dot(_X[tri->index], g);
        }
    }
}

void HeatGeodesic::solve_poisson()
{
    auto start = std::chrono::steady_clock::now();

    Eigen::VectorXd b(_div.size());

    for (int i = 0; i < b.size(); ++i)
        b[i] = _div[i];

    Eigen::VectorXd phi = _poisson_solver.solve(b);

    double min_phi = phi.minCoeff();

    for (int i = 0; i < phi.size(); ++i)
        _phi[i] = phi[i] - min_phi;

    poisson_seconds = seconds_since(start);
}

void HeatGeodesic::compute(const std::vector<int> &sources)
{
	if (!ready() || sources.empty())
		return;

	heat_diffusion(sources);

	auto start = std::chrono::steady_clock::now();
	compute_gradient();
	compute_divergence();
	field_seconds = seconds_since(start);

	solve_poisson();
}
