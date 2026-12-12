// The adapter of this package between the Kalman, TypedLinearAlgebra, and SparseLinearAlgebra libraries and
// mp-units: what the typed motion models need, and nothing else.
#ifndef TYPED_LINEAR_ALGEBRA_H
#define TYPED_LINEAR_ALGEBRA_H

#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>

#include "fcarouge/kalman.hpp"
#include "fcarouge/sparse_linear_algebra.hpp"
#include "fcarouge/typed_linear_algebra.hpp"
#include "mp-units/framework/quantity.h"
#include "mp-units/math.h"
#include "mp-units/systems/si.h"

namespace fcarouge
{
// A quantity element is stored as its numerical value in its own unit, and a stored value is read back as a
// quantity of that unit.
template <typename To, mp_units::Quantity From>
struct element_caster<To, From>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> To
  {
    static_assert(std::same_as<typename From::rep, std::remove_cvref_t<To>>);
    return value.numerical_value_in(From::unit);
  }
};

template <mp_units::Quantity To, typename From>
struct element_caster<To, From>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> To
  {
    static_assert(std::same_as<typename To::rep, std::remove_cvref_t<From>>);
    return value * To::reference;
  }
};

// A quantity reference cannot be materialized out of a stored number: a reference read gives a constant
// value, so that an assignment through it, a write that would be lost, does not compile.
template <mp_units::Quantity To, typename From>
struct element_caster<To &, From &>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> const To
  {
    static_assert(std::same_as<typename To::rep, std::remove_cvref_t<From>>);
    return value * To::reference;
  }
};

// Kalman names the matrices of a filter by dividing its column vectors, F = state / state, H = output / state,
// a division SparseLinearAlgebra rejects for a non-square denominator. Declared only: it names the type, and a
// run-time use fails to link.
template <typename Type, auto Lhs, auto Rhs>
  requires(Lhs.columns == 1 && Rhs.columns == 1 && Rhs.rows > 1)
auto operator/(const sparse_matrix<Type, Lhs> &, const sparse_matrix<Type, Rhs> &)
    -> sparse_matrix<Type, sparse::dense<Lhs.rows, Rhs.rows>>;
}  // namespace fcarouge

/// A typed matrix of quantities is never a quantity's representation: without this, mp-units'
/// `quantity * value` tests the matrix as a representation, `matrix * mag<1>`, which fails to
/// compile inside the typed linear algebra instead of declining. Every typed matrix here holds
/// quantities.
template<typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr bool mp_units::disable_representation<
  fcarouge::typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{true};

namespace fcarouge::kalman_filter::internal
{
// The transpose of a SparseLinearAlgebra storage, through its free transposed().
template <typename Type, auto Pattern>
struct transposes<sparse_matrix<Type, Pattern>>
{
  [[nodiscard]] static constexpr auto operator()(const sparse_matrix<Type, Pattern> &value)
  {
    return transposed(value);
  }
};

// The transpose of a typed matrix: the transposed storage, the indexes exchanged.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
struct transposes<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>
{
  [[nodiscard]] static constexpr auto operator()(
    const typed_matrix<Matrix, RowIndexes, ColumnIndexes> &value)
  {
    return typed_matrix<evaluate<transpose<Matrix>>, ColumnIndexes, RowIndexes>{t(value.data())};
  }
};

// The zero matrix of a SparseLinearAlgebra storage: zero initialized.
template <typename Type, auto Pattern>
inline constexpr sparse_matrix<Type, Pattern> zero<sparse_matrix<Type, Pattern>>{};

// The one matrix of a SparseLinearAlgebra storage: ones on its stored diagonal.
template <typename Type, auto Pattern>
inline constexpr sparse_matrix<Type, Pattern> one<sparse_matrix<Type, Pattern>>{[] {
  sparse_matrix<Type, Pattern> value;
  for (std::size_t i{0}; i < Pattern.rows && i < Pattern.columns; ++i) {
    if (Pattern.stores(i, i)) {
      value.data()[Pattern.index_of(i, i)] = Type{1};
    }
  }
  return value;
}()};

// The zero and one typed matrices, of the zero and one storages.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr typed_matrix<Matrix, RowIndexes, ColumnIndexes>
  zero<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{zero<Matrix>};

template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr typed_matrix<Matrix, RowIndexes, ColumnIndexes>
  one<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{one<Matrix>};
}  // namespace fcarouge::kalman_filter::internal

namespace multi_target_kf::typed
{
template <auto Reference>
using Quantity = mp_units::quantity<Reference, double>;

using Length = Quantity<mp_units::si::metre>;
using Speed = Quantity<mp_units::si::metre / mp_units::si::second>;
using Acceleration = Quantity<mp_units::si::metre / (mp_units::si::second * mp_units::si::second)>;
using Time = Quantity<mp_units::si::second>;
using AngularSpeed = Quantity<mp_units::si::radian / mp_units::si::second>;

// Pixel counts along an image's columns and rows: both are counts, but adding a horizontal count to a vertical
// one is a defect.
inline constexpr struct pixel_x : mp_units::quantity_spec<mp_units::dimensionless, mp_units::strict_kind>
{
} pixel_x;
inline constexpr struct pixel_y : mp_units::quantity_spec<mp_units::dimensionless, mp_units::strict_kind>
{
} pixel_y;

// Their units, of the kinds above. Units rather than the references pixel_x[one] and pixel_y[one]: Clang 22
// rejects a quantity of a named quantity specification, which Clang 20 and 21 accept.
inline constexpr struct horizontal_pixel final
  : mp_units::named_unit<"px_x", mp_units::one, mp_units::kind_of<pixel_x>>
{
} horizontal_pixel;
inline constexpr struct vertical_pixel final
  : mp_units::named_unit<"px_y", mp_units::one, mp_units::kind_of<pixel_y>>
{
} vertical_pixel;

using HorizontalPixels = Quantity<horizontal_pixel>;
using VerticalPixels = Quantity<vertical_pixel>;

/// A column vector of the given element types.
template <typename... Types>
using Vector = fcarouge::typed_column_vector<
  fcarouge::sparse_matrix<double, fcarouge::sparse::dense<sizeof...(Types), 1>>, Types...>;

/// A dense matrix indexed by the rows of a column vector and the columns of another.
template <typename Rows, typename Columns>
using Matrix = fcarouge::typed_matrix<
  fcarouge::sparse_matrix<double, fcarouge::sparse::dense<Rows::rows, Columns::rows>>,
  typename Rows::row_indexes, typename Columns::row_indexes>;

/// The position of a measurement or a target, the extent of a box: three lengths, and the measurements'
/// velocities and accelerations, with their covariances.
using Position = Vector<Length, Length, Length>;
using PositionCovariance = Matrix<Position, Position>;
using Velocity = Vector<Speed, Speed, Speed>;
using VelocityCovariance = Matrix<Velocity, Velocity>;
using AngularVelocity = Vector<AngularSpeed, AngularSpeed, AngularSpeed>;
using AngularVelocityCovariance = Matrix<AngularVelocity, AngularVelocity>;
using LinearAcceleration = Vector<Acceleration, Acceleration, Acceleration>;
using LinearAccelerationCovariance = Matrix<LinearAcceleration, LinearAcceleration>;

/// The type of an element of a typed matrix.
template <typename Typed, std::size_t Row, std::size_t Column = 0>
using Element = fcarouge::tla::element_at<Typed, Row, Column>;

/// The numerical value of an element, in the unit of its type.
template <std::size_t Row, std::size_t Column, typename Typed>
[[nodiscard]] constexpr double value_of(const Typed & matrix)
{
  return matrix.template at<Row, Column>().numerical_value_in(Element<Typed, Row, Column>::unit);
}

template <std::size_t Row, typename Typed>
[[nodiscard]] constexpr double value_of(const Typed & vector)
{
  return vector.template at<Row>().numerical_value_in(Element<Typed, Row>::unit);
}

/// A three-element vector of the given numbers, each in its element's unit, and a diagonal covariance of the
/// given variances: the boundary with the messages.
template <typename Typed>
[[nodiscard]] constexpr Typed vector_of(const double x, const double y, const double z)
{
  return Typed{x * Element<Typed, 0>::reference, y * Element<Typed, 1>::reference,
               z * Element<Typed, 2>::reference};
}

template <typename Typed>
[[nodiscard]] constexpr Typed diagonal_of(const double x, const double y, const double z)
{
  Typed result{};
  result.template at<0, 0>(x * Element<Typed, 0, 0>::reference);
  result.template at<1, 1>(y * Element<Typed, 1, 1>::reference);
  result.template at<2, 2>(z * Element<Typed, 2, 2>::reference);
  return result;
}

/// The Euclidean norm of a three-element vector of one unit.
template <typename Typed>
[[nodiscard]] auto norm(const Typed & vector)
{
  const auto x{vector.template at<0>()};
  const auto y{vector.template at<1>()};
  const auto z{vector.template at<2>()};
  return mp_units::sqrt(x * x + y * y + z * z);
}
}  // namespace multi_target_kf::typed

#endif  // TYPED_LINEAR_ALGEBRA_H
