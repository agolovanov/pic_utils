import h5py
import numpy as np
import pint
import pytest
from utils import assert_dicts_equal

from pic_utils import hdf5

ureg = pint.get_application_registry()


def test_save_load_dict(tmp_path):
    d = {
        'a': np.linspace(0, 10, 100) ** 2,
        'b': np.linspace(0, 20, 100).reshape((5, -1)) ** 3 * ureg.kg / ureg.cm**-3,
        'c': {'c_sub': np.linspace(5, -3, 10)},
        'd': 10,
        'e': 9.7 * ureg.keV,
        'f': None,
        'g': np.ndarray([]),
        'h': 'TestString',
        'i': 'ТестоваяСтрока',
    }

    output = tmp_path / 'test.h5'

    hdf5.save_dict(output, d)
    d_read = hdf5.load_dict(output)

    assert_dicts_equal(d, d_read)

    d['a'] = np.linspace(-3, 12, 50)
    hdf5.save_dict(output, d, overwrite=True)
    d_read = hdf5.load_dict(output)

    assert_dicts_equal(d, d_read)


@pytest.mark.parametrize('file_class', [h5py.File, hdf5.File])
def test_supported_values_round_trip(tmp_path, file_class):
    data = {
        'array': np.arange(6).reshape(2, 3),
        'quantity': np.arange(6).reshape(2, 3) * ureg.cm,
        'scalar': 3.5,
        'temperature': ureg.Quantity(20, 'degC'),
        'dimensionless': ureg.Quantity(np.arange(3), ''),
        'none': None,
        'empty': np.array([]),
        'text': 'ТестоваяСтрока',
        'nested': {'energy': 9.7 * ureg.keV, 'empty_dict': {}},
    }
    output = tmp_path / 'values.h5'
    with file_class(output, 'w') as file:
        hdf5.save_dict(file, data)
        assert_dicts_equal(data, hdf5.load_dict(file))
        assert file.id.valid
        if file_class is hdf5.File:
            expected = {key: value for key, value in data.items() if key != 'nested'}
            assert_dicts_equal(expected, {key: file[key] for key in expected})

    with h5py.File(output, 'r') as file:
        assert_dicts_equal(data, hdf5.load_dict(file))


def test_file_assignment(tmp_path):
    data = {
        'quantity': np.arange(6).reshape(2, 3) * ureg.cm,
        'none': None,
        'text': 'Текст',
        'nested': {'temperature': ureg.Quantity(20, 'degC'), 'empty': {}},
    }
    output = tmp_path / 'assignment.h5'
    with hdf5.File(output, 'w') as file:
        assert isinstance(file, h5py.File)
        file['group/data'] = data
        assert_dicts_equal(data, hdf5.load_dict(file['group/data']))

        quantity = file['group/data/quantity']
        assert isinstance(quantity, pint.Quantity)
        np.testing.assert_array_equal(quantity.magnitude, data['quantity'].magnitude)
        assert quantity.units == ureg.cm
        assert file['group/data/none'] is None
        assert file['group/data/text'] == 'Текст'

        # Explicit h5py APIs still permit linking and dataset metadata access.
        dataset = file.require_dataset('group/data/quantity', quantity.shape, quantity.dtype)
        assert dataset.attrs['units'] == 'centimeter'

        file['hard_link'] = dataset
        file['soft_link'] = h5py.SoftLink(dataset.name)
        file['datatype'] = np.dtype('float64')
        assert file.require_dataset('hard_link', quantity.shape, quantity.dtype) == dataset
        assert file.require_dataset('soft_link', quantity.shape, quantity.dtype) == dataset
        np.testing.assert_array_equal(file['hard_link'].magnitude, quantity.magnitude)
        np.testing.assert_array_equal(file['soft_link'].magnitude, quantity.magnitude)
        assert isinstance(file['datatype'], h5py.Datatype)
        file.attrs['description'] = 'ordinary attributes'

    # Lookup results remain usable after closing the file.
    np.testing.assert_array_equal(quantity.magnitude, data['quantity'].magnitude)
    assert quantity.units == ureg.cm

    with h5py.File(output, 'r') as file:
        assert file['group/data/none'].attrs['array_type'] == 'None'
        assert file.attrs['description'] == 'ordinary attributes'


@pytest.mark.parametrize('value', [None, np.arange(3), np.arange(3) * ureg.cm, {'new': 1}, {}])
@pytest.mark.parametrize('existing', ['dataset', 'group'])
def test_assignment_rejects_existing_names(tmp_path, value, existing):
    with hdf5.File(tmp_path / 'existing.h5', 'w') as file:
        if existing == 'dataset':
            file['entry'] = np.arange(3)
        else:
            file['entry'] = {'original': 1}
        with pytest.raises((ValueError, OSError)):
            file['entry'] = value
        if existing == 'dataset':
            np.testing.assert_array_equal(file['entry'], np.arange(3))
        else:
            assert list(file['entry']) == ['original']


def test_group_access_paths(tmp_path):
    with hdf5.File(tmp_path / 'groups.h5', 'w') as file:
        created = file.create_group('group')
        groups = [
            created,
            file['group'],
            file.get('group'),
            file.require_group('group'),
            file.require_group('new'),
            next(iter(file.values())),
            next(iter(file.items()))[1],
            hdf5.Group(created.id),
        ]
        for index, group in enumerate(groups):
            assert isinstance(group, hdf5.Group)
            assert isinstance(group, h5py.Group)
            group[f'value_{index}'] = {'quantity': np.arange(3) * ureg.cm}
            value = hdf5.load_array(group[f'value_{index}'], 'quantity')
            np.testing.assert_array_equal(value.magnitude, np.arange(3))
            assert value.units == ureg.cm

        assert file.get('missing', created) is created
        assert file.get('group', getclass=True) is h5py.Group
        assert isinstance(file.get('group', getlink=True), h5py.HardLink)


def test_get_and_iteration_decode_values(tmp_path):
    with hdf5.File(tmp_path / 'lookup.h5', 'w') as file:
        file['quantity'] = np.arange(3) * ureg.cm
        file['none'] = None
        file['text'] = 'Текст'
        assert_dicts_equal(
            {'quantity': np.arange(3) * ureg.cm, 'none': None, 'text': 'Текст'},
            dict(file.items()),
        )
        values = list(file.values())
        assert values[0] is None
        np.testing.assert_array_equal(values[1].magnitude, np.arange(3))
        assert values[2] == 'Текст'
        quantity = file.get('quantity')
        assert quantity.units == ureg.cm
        np.testing.assert_array_equal(quantity.magnitude, np.arange(3))
        assert file.get('none', 'fallback') is None
        assert file.get('missing', 'fallback') == 'fallback'
        assert file.get('quantity', getclass=True) is h5py.Dataset
        assert isinstance(file.get('quantity', getlink=True), h5py.HardLink)
        with pytest.raises(KeyError):
            file['missing']


def test_create_dataset_preserves_h5py_options(tmp_path):
    with hdf5.File(tmp_path / 'datasets.h5', 'w') as file:
        quantity = np.arange(6).reshape(2, 3) * ureg.cm
        dataset = file.create_dataset('group/quantity', data=quantity, compression='gzip', dtype='float32')
        assert dataset.compression == 'gzip'
        assert dataset.dtype == np.dtype('float32')
        np.testing.assert_array_equal(hdf5.load_array(file['group'], 'quantity').magnitude, quantity.magnitude)
        assert hdf5.load_array(file['group'], 'quantity').units == quantity.units

        blank = file.create_dataset('blank', shape=(3,), dtype='int32', fillvalue=7)
        np.testing.assert_array_equal(blank[()], [7, 7, 7])
        null = file.create_dataset('null', dtype='float64')
        assert null.shape is None
        assert 'array_type' not in null.attrs
        assert isinstance(file['null'], h5py.Empty)
        assert file.require_dataset('group/quantity', quantity.shape, 'float32') == dataset


@pytest.mark.parametrize('file_class', [h5py.File, hdf5.File])
def test_save_dict_merges_and_preserves_compression(tmp_path, file_class):
    with file_class(tmp_path / 'compressed.h5', 'w') as file:
        data = {'nested': {'quantity': np.arange(3) * ureg.cm, 'kept': np.arange(2)}}
        hdf5.save_dict(file, data, compressed=True)
        replacement = np.arange(6).reshape(2, 3) * ureg.mm
        hdf5.save_dict(file, {'nested': {'quantity': replacement}}, overwrite=True, compressed=True)

        assert file.require_dataset('nested/quantity', replacement.shape, replacement.dtype).compression == 'gzip'
        assert file.require_dataset('nested/kept', (2,), data['nested']['kept'].dtype).compression == 'gzip'
        assert_dicts_equal(
            {'nested': {'quantity': replacement, 'kept': data['nested']['kept']}},
            hdf5.load_dict(file),
        )
        with pytest.raises(ValueError, match='already exists'):
            hdf5.save_dict(file, {'nested': {'quantity': replacement}})


def test_path_helpers_close_files(tmp_path, monkeypatch):
    opened = []
    original_file = h5py.File

    def track_file(*args, **kwargs):
        file = original_file(*args, **kwargs)
        opened.append(file)
        return file

    monkeypatch.setattr(hdf5.h5py, 'File', track_file)
    output = tmp_path / 'closing.h5'
    hdf5.save_dict(output, {'array': np.arange(3)})
    assert len(opened) == 1
    assert not opened[-1].id.valid

    hdf5.load_dict(output)
    assert len(opened) == 2
    assert not opened[-1].id.valid

    with pytest.raises(ValueError, match='already exists'):
        hdf5.save_dict(output, {'array': np.arange(3)})
    assert len(opened) == 3
    assert not opened[-1].id.valid

    with original_file(output, 'a') as file:
        file['array'].attrs['units'] = 'undefined_test_unit'
    with pytest.raises(pint.errors.UndefinedUnitError):
        hdf5.load_dict(output)
    assert len(opened) == 4
    assert not opened[-1].id.valid
